"""Audited local integration, without executing imported V6--V10 scripts.

Raw sources and V5 stay immutable. Comparison tables keep protocol identities;
no cross-protocol pooled survival or claimed sum of independent trajectories.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/pra_counterrotating_multipoles')]
import numpy as np
from scipy.stats import t
from three_phase_trap.external_spectral import rf_model,values,centre_launch,radial,radial_predictions
from three_phase_trap.counterrotating import centre_to_lab
from three_phase_trap.compiled_acceptance import library,compiled_segment,compiled_rhs,packed
OUT=ROOT/'outputs/pra_counterrotating_multipoles/external_v6_v10';RAW=OUT/'raw';AN=OUT/'analysis';V10=RAW/'V10_general';V5=ROOT/'outputs/pra_counterrotating_multipoles/v5'
STATUS={0:'escaped',1:'retained',2:'initial_exit',3:'numerical_error'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def js(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def write(name,value):
    path=AN/name;path.parent.mkdir(parents=True,exist_ok=True)
    def scalar(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    if name.endswith('.json'):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=scalar)+'\n',encoding='utf-8')
    else:
        with path.open('w',encoding='utf-8',newline='') as stream:
            w=csv.DictWriter(stream,fieldnames=list(value[0]),lineterminator='\n');w.writeheader();w.writerows(value)


def outcome_file(path):
    result={}
    for row in rows(path):
        i=int(row['id']);code=int(row['status']);timepoint=float(row['exit_rf'])
        if i in result or code not in STATUS or not math.isfinite(timepoint) or not 0<=timepoint<=1000:raise ValueError('Invalid status/time/duplicate ID: '+str(path))
        if code==1 and timepoint!=1000 or code==2 and timepoint!=0:raise ValueError('Censor/initial-exit meaning differs')
        result[i]=dict(status=STATUS[code],first_exit_RF=timepoint if code in (0,2) else None,reached_RF=timepoint)
    if set(result)!=set(range(len(result))):raise ValueError('Noncontiguous cohort IDs')
    return result


def source_inventory():
    index=js(OUT/'IMPORT_MANIFEST.json');series=[];groups=defaultdict(list);schema=Counter();total=Counter()
    for rel,item in index['files'].items():
        if not rel.endswith('.csv'):continue
        path=OUT/rel
        with path.open(encoding='utf-8-sig',newline='') as f:header=next(csv.reader(f),[])
        if header!=['id','status','exit_rf']:continue
        data=outcome_file(path);root=Path(rel).parts[1];relative=Path(rel).relative_to(Path('raw')/root).as_posix()
        counts=Counter(x['status'] for x in data.values());kind='archived_reference' if 'provenance' in Path(relative).parts else 'step_or_integrator_control' if any(s in relative.lower() for s in ('dop','y32','y64','rf64')) else 'reported_RF_series'
        record=dict(campaign=root,source=path.relative_to(ROOT).as_posix(),series=path.parent.relative_to(RAW/root).as_posix(),file=path.name,
            role=kind,points=len(data),retained=counts['retained'],escaped=counts['escaped'],initial_exit=counts['initial_exit'],numerical_error=counts['numerical_error'],
            sha256=item['sha256'],cohort_ID_namespace='source file + campaign; integers alone are not global identities',independent_population_count='not inferred from CSV identity')
        series.append(record);groups[item['sha256']].append(record['source']);total[root]+=len(data)
    dup=[dict(sha256=key,paths=value,interpretation='Byte aliases only; identical all-retained CSVs can also arise in different physical cases. Not used to deduplicate independent experiments.') for key,value in groups.items() if len(value)>1]
    write('external_RF_series.csv',series);write('byte_alias_groups.json',dup)
    write('source_inventory_audit.json',dict(status='PASS',RF_source_files=len(series),source_rows_including_controls_and_references=dict(total),
        unresolved=sum(x['numerical_error'] for x in series),byte_alias_groups=len(dup),
        statistical_policy='No total of independent trajectories is assigned to these source-row counts; controls, shared starts and retrospective copies remain distinct.'))
    print('inventoried',len(series),'RF files',flush=True)


def v10_data():
    main=js(V10/'protocol.json');mixed=js(V10/'mixed_external/protocol.json');cfgs=main['rows']+mixed['rows'];summaries={int(x['id']):x for x in rows(V10/'final_summary.csv')}
    slow={int(x['id']):x for x in rows(V10/'mixed_external/slow_summary.csv')}
    for row in rows(V10/'mixed_external/summary.csv'):
        case=int(row['id'])
        if case in summaries:raise ValueError('Main/mixed case ID collision')
        summaries[case]=dict(row,hybrid=slow[case]['slowfull'],hybrid_err=slow[case]['slowfull_err'],hybrid_acc=slow[case]['slowfull_acc'])
    if {x['id'] for x in cfgs}!=set(range(130)) or set(summaries)!=set(range(130)):raise ValueError('V10 130-case matrix incomplete')
    for p in (main,mixed):
        if p['horizon']!=1000 or p['rho_i']!=.9375 or p['chi']!=.244:raise ValueError('Unexpected protocol')
    return main,mixed,cfgs,summaries


def analyze_v10():
    main,mixed,cfgs,summaries=v10_data();pred={}
    for path in (V10/'holdout_predictions.csv',V10/'mixed_external/individual_predictions.csv'):
        for row in rows(path):
            key=int(row['case']),int(row['id'])
            if key in pred:raise ValueError('Prediction namespace overlap')
            pred[key]={k:int(row[k]) for k in ('RF','M0','Mmu','Mfull')}
    if len(pred)!=130*512:raise ValueError('Incomplete held-out predictions')
    benchmarks=[];individual=[];case_registry=[];CI_errors=[];radial_mismatches=0
    start_main=np.loadtxt(V10/'starts_holdout.txt');start_mixed=np.loadtxt(V10/'mixed_external/starts.txt')
    if start_main.shape!=(512,4) or start_mixed.shape!=(512,4):raise ValueError('Unexpected starts shape')
    for cfg in cfgs:
        case=cfg['id'];is_mixed=case>=106;folder=V10/'mixed_external' if is_mixed else V10;path=folder/f'rf128/{case}.csv' if is_mixed else V10/f'holdout128/{case}.csv';data=outcome_file(path)
        if len(data)!=512:raise ValueError('Holdout cohort size differs')
        starts=start_mixed if is_mixed else start_main;is_radial=radial(cfg['terms']);exact=radial_predictions(cfg['terms'],cfg['g'],cfg['eta'],starts,.244) if is_radial else None
        slow=None if is_radial else {int(x['id']):x for x in rows(folder/f'slow32/{case}.csv' if is_mixed else V10/f'holdout_slow32/{case}.csv')}
        yy=[];bare=[];micro=[];hybrid=[];full_static=[]
        for i in range(512):
            pp=pred[case,i];rf=data[i]['status']=='retained'
            if pp['RF']!=int(rf) or any(v not in (0,1) for v in pp.values()):raise ValueError('RF/prediction labels disagree')
            if exact is not None:
                radial_mismatches+=int(any(int(exact[j,i])!=pp[k] for j,k in enumerate(('M0','Mmu','Mfull'))))
                bs,ms,hs=pp['M0'],pp['Mmu'],pp['Mfull']
            else:
                ss=slow[i]
                if any(int(ss[k]) not in (0,1) for k in ('slow0','slowmu','slowfull','lab','labchi')):raise ValueError('Slow binary codes differ')
                bs,ms,hs=(int(ss[k]) for k in ('slow0','slowmu','slowfull'))
            yy.append(int(rf));bare.append(bs);micro.append(ms);hybrid.append(hs);full_static.append(pp['Mfull'])
            individual.append(dict(campaign='external_V10_mixed' if is_mixed else 'external_V10_holdout',case=f'ext10_{case:03d}',id=i,scramble=i//64,
                RF_status=data[i]['status'],first_exit_RF=data[i]['first_exit_RF'],reached_RF=data[i]['reached_RF'],bare_prediction=bs,micro_prediction=ms,hybrid_prediction=hs,static_full_prediction=pp['Mfull']))
        rf_pct=100*np.mean(yy);model_pct=100*np.mean(hybrid);sd=np.asarray(yy).reshape(8,64).mean(axis=1).std(ddof=1)
        half=float(100*t.ppf(.975,7)*sd/math.sqrt(8));reported=summaries[case]
        for actual,key in [(rf_pct,'rf128'),(model_pct,'hybrid'),(model_pct-rf_pct,'hybrid_err'),(100*np.mean(np.array(hybrid)==yy),'hybrid_acc')]:
            if not math.isclose(actual,float(reported[key]),abs_tol=1e-10):raise ValueError('Final V10 summary arithmetic differs: '+str(case)+' '+key)
        if not math.isclose(half,float(reported['rf_ci_half_pp']),abs_tol=1e-10):raise ValueError('Scramble CI differs')
        benchmarks.append(dict(case=f'ext10_{case:03d}',category=cfg['category'],label=cfg['label'],points=512,scrambles=8,radial=is_radial,
            RF_pct=rf_pct,bare_pct=100*np.mean(bare),micro_pct=100*np.mean(micro),hybrid_pct=model_pct,hybrid_error_pp=model_pct-rf_pct,
            abs_error_pp=abs(model_pct-rf_pct),individual_agreement_pct=100*np.mean(np.array(hybrid)==yy),RF_CI95_half_pp=half,
            static_full_error_pp=100*np.mean(full_static)-rf_pct,chi_star=.244,field_representation='projected V3 N48' if cfg['category']=='FEM_h50_sym' else 'prescribed polynomial'))
        case_registry.append(dict(campaign='external_V10',case_id=f'ext10_{case:03d}',record_grain='case across 8 scrambles',category=cfg['category'],g=cfg['g'],eta=cfg['eta'],phase_rad=cfg['phase'],
            horizon_RF=1000,launch='fixed_centre + leading forward map',points=512,replicates=8,RF_retained=sum(yy),field_representation=benchmarks[-1]['field_representation'],
            backend='Yoshida4_128',event='cubic Hermite/Bezier subdivision depth18',start_source_sha256=sha(folder/'starts.txt' if is_mixed else V10/'starts_holdout.txt'),
            field_contract='dimensionless acceleration coefficients f,h include coupling and degree',source=path.relative_to(ROOT).as_posix()))
    if radial_mismatches:raise ValueError('Independent radial predictions disagree')
    metrics=[]
    for group in ['all',*sorted({x['category'] for x in benchmarks})]:
        rr=benchmarks if group=='all' else [x for x in benchmarks if x['category']==group]
        metrics.append(dict(category=group,cases=len(rr),MAE_bare_pp=float(np.mean([abs(x['bare_pct']-x['RF_pct']) for x in rr])),
            MAE_micro_pp=float(np.mean([abs(x['micro_pct']-x['RF_pct']) for x in rr])),MAE_hybrid_pp=float(np.mean([x['abs_error_pp'] for x in rr])),
            max_abs_error_pp=max(x['abs_error_pp'] for x in rr),mean_individual_agreement_pct=float(np.mean([x['individual_agreement_pct'] for x in rr]))))
    expected=js(V10/'audit.json');allm=metrics[0]
    if not math.isclose(allm['MAE_hybrid_pp'],expected['MAE_pp'],abs_tol=1e-12):raise ValueError('Aggregate MAE differs')
    write('V10_recomputed_benchmark.csv',benchmarks);write('V10_normalized_holdout_outcomes.csv',individual);write('V10_recomputed_metrics.csv',metrics)
    # Preserve the different record grains instead of silently pooling them.
    combined=[]
    for x in rows(V5/'synthetic/analysis/cases.csv'):
        combined.append(dict(campaign='local_V5_D',case_id='v5_'+x['case_id'],record_grain='single scramble',category='two_pure_counterrotating',g=x['g'],eta=x['eta'],phase_rad=x['phase_rad'],horizon_RF=1000,
            launch=x['launch_protocol'],points=x['points'],replicates=1,RF_retained=x['RF_retained'],field_representation='prescribed polynomial',backend='adaptive_DOP853_cap16',
            event='DOP853 dense first outward root',start_source_sha256='case config/start manifest',field_contract='potential quadratures plus coupling',source='outputs/pra_counterrotating_multipoles/v5/synthetic/analysis/cases.csv'))
    write('combined_case_registry.csv',combined+case_registry)
    write('V10_analysis_audit.json',dict(status='PASS',cases=130,normalized_holdout_rows=len(individual),radial_prediction_mismatches=0,
        radial_cases=sum(x['radial'] for x in benchmarks),CI_recomputed_cases=130,within_2pp=sum(x['abs_error_pp']<=2 for x in benchmarks),within_5pp=sum(x['abs_error_pp']<=5 for x in benchmarks),
        metrics=allm,V5_case_records=len(combined),V10_case_records=130,
        pooling='Not performed: different fields/parameters, start populations, integration and event rules. Combined registry is an index, not a pooled estimator.'))
    print('V10 arithmetic and central predictions PASS',allm,flush=True)


def bridge_checks():
    main,mixed,cfgs,_=v10_data();rng=np.random.default_rng(20261206);maxforce=0.;maxlaunch=0.;mean_error=0.;maxenv=0.
    library()
    for cfg in cfgs:
        model=rf_model(cfg['terms'],cfg['phase'])
        for _ in range(3):
            radius=.9*math.sqrt(rng.random());angle=rng.uniform(0,2*math.pi);z=radius*np.exp(1j*angle);tau=rng.uniform(0,30)
            f,h,df,dh=values(cfg['terms'],z);a=tau+cfg['phase'];expected=-np.conj(f*np.exp(-1j*a)+h*np.exp(1j*a))
            actual=compiled_rhs(model,[z.real,z.imag,.003,-.002],tau)[2:]
            maxforce=max(maxforce,float(np.max(abs(actual-np.array([expected.real,expected.imag])))))
            centre=np.array([z.real,z.imag,.003,-.002]);lab,_=centre_to_lab(model,centre,0.,require_regular=False)
            phase=cfg['phase'];d=f*np.exp(-1j*phase)+h*np.exp(1j*phase);der=df*np.exp(-1j*phase)+dh*np.exp(1j*phase);dt=1j*(-f*np.exp(-1j*phase)+h*np.exp(1j*phase));v=.003-.002j
            independent=np.r_[[complex(z+np.conj(d)).real,complex(z+np.conj(d)).imag],[complex(v+np.conj(der*v+dt)).real,complex(v+np.conj(der*v+dt)).imag]]
            maxlaunch=max(maxlaunch,float(np.max(abs(lab-independent))))
            angles=np.arange(128)*2*np.pi/128;dd=f*np.exp(-1j*angles)+h*np.exp(1j*angles)
            mean_error=max(mean_error,float(abs(np.mean(abs(dd)**2)-(abs(f)**2+abs(h)**2))))
            # Exact alignment phase gives the envelope, independent of sampling.
            aligned=(np.angle(f)-np.angle(h))/2 if f!=0 and h!=0 else 0.
            maxenv=max(maxenv,float(abs(abs(f*np.exp(-1j*aligned)+h*np.exp(1j*aligned))-(abs(f)+abs(h)))))
    if maxforce>1e-12 or maxlaunch>1e-12 or mean_error>1e-12 or maxenv>1e-12:raise ValueError('Spectral/force/launch bridge failed')
    source=V10/'provenance/V3_rf_scan.cpp';old=ROOT/'outputs/geometry_mechanism/geometry_v3/rf_scan.cpp'
    audit=dict(status='PASS',models=130,points_per_model=3,max_abs_force_residual=maxforce,max_abs_lab_launch_residual=maxlaunch,
        max_abs_phase_average_residual=mean_error,max_abs_envelope_residual=maxenv,
        V3_producer_exact_match=sha(source)==sha(old),external_gref=main['gref'],V5_gref=js(V5/'configs/protocol.json')['g_ref'],
        external_vs_V5_relative_gref_difference=main['gref']/js(V5/'configs/protocol.json')['g_ref']-1,
        interpretation='Analytic conventions agree after explicit conversion. This does not equate ensembles, events, full FEM fields or empirical chi cutoff with a rigorous RF theorem.')
    write('spectral_bridge_audit.json',audit);print('Spectral force/launch bridge PASS',flush=True)


def diagnostic_rf():
    _,_,cfgs,_=v10_data();byid={x['id']:x for x in cfgs};ids=[0,3,13,64,67,80,89,100,101,102,103,104,105,106,129];points=[0,1,7,63,64,127,255,511]
    spec=dict(purpose='Deterministic diagnostic sample; includes previously reported difficult cases, not a random population control',cases=ids,IDs=points,
        profiles=[16,64],new_RF=240,rtol=2e-10,atol=2e-12,horizon_RF=1000,adapter_sha256=sha(ROOT/'src/three_phase_trap/external_spectral.py'),
        runner_sha256=sha(Path(__file__)),backend_sha256=sha(ROOT/'outputs/article_control_study/v6/build/dop853_n48.dll'))
    path=AN/'RF_diagnostic_design.json'
    if path.exists() and js(path)!=spec:raise ValueError('Frozen diagnostic design changed')
    write('RF_diagnostic_design.json',spec);library();tasks=[]
    for case in ids:
        cfg=byid[case];folder=V10/'mixed_external' if case>=106 else V10;starts=np.loadtxt(folder/'starts.txt' if case>=106 else V10/'starts_holdout.txt');model=rf_model(cfg['terms'],cfg['phase']);ref=outcome_file(folder/f'rf128/{case}.csv' if case>=106 else V10/f'holdout128/{case}.csv')
        for i in points:
            initial=centre_launch(cfg['terms'],cfg['g'],cfg['eta'],starts[i]);lab,_=centre_to_lab(model,initial,0.,require_regular=False)
            for cap in (16,64):tasks.append((case,i,cap,model,lab,ref[i]))
    def job(task):
        case,i,cap,model,lab,ref=task
        if np.linalg.norm(lab[:2])>=1:status='initial_exit';event=0.;reached=0.;nfev=0
        else:
            result,stats=compiled_segment(model,lab,0.,1000.,rtol=2e-10,atol=2e-12,max_step_rf=1/cap,samples_per_rf=1)
            status=result.status;event=result.escape_period;reached=result.reached_period;nfev=result.nfev
        return dict(case=case,id=i,cap=cap,status=status,first_exit_RF=event,reached_RF=reached,external_status=ref['status'],external_exit_RF=ref['first_exit_RF'],
            status_disagreement=status!=ref['status'],nfev=nfev,lab_x=lab[0],lab_y=lab[1],lab_vx_tau=lab[2],lab_vy_tau=lab[3])
    began=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(job,tasks))
    write('RF_diagnostic_outcomes.csv',result);lookup={(x['case'],x['id'],x['cap']):x for x in result}
    audit=dict(status='PASS_WITH_METHOD_LIMITS',new_RF=len(result),wall_seconds=time.perf_counter()-began,
        numerical_errors=sum(x['status']=='numerical_error' for x in result),disagreements_vs_external={str(cap):sum(x['status_disagreement'] for x in result if x['cap']==cap) for cap in (16,64)},
        adaptive_cap16_vs_cap64_disagreements=sum(lookup[case,i,16]['status']!=lookup[case,i,64]['status'] for case in ids for i in points),
        scope='15 selected cases x 8 IDs. Diagnostic, not a convergence certificate for 130-case population or a new estimate of MAE.')
    if audit['numerical_errors']:audit['status']='COMPLETE_WITH_UNRESOLVED_NUMERICS'
    write('RF_diagnostic_audit.json',audit);print(audit,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inventory',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--bridge',action='store_true');p.add_argument('--rf-diagnostic',action='store_true');a=p.parse_args()
    if a.inventory:source_inventory()
    if a.analyze:analyze_v10()
    if a.bridge:bridge_checks()
    if a.rf_diagnostic:diagnostic_rf()
