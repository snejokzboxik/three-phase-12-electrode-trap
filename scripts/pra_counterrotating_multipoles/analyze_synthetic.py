"""Stage D paired scramble statistics, conditional decisions and full ID audit."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t
import averaged_synthetic as a
import run_synthetic as d
c=d.c
from acceptance_integral import acceptance_probability
OUT=d.OUT / 'analysis'
PAIRS=[(2,3),(2,4),(3,6),(4,8),(4,12),(6,12)]
KNOWN={'retained','escaped','initial_exit'}


def signature(case,cap=True):
    i=case['identity'];f=i['field'];par=i['params']
    return (f['p'],f['n'],f['beta'],par['g_scale'],par['eta'],i['phase_rad'],i['launch_protocol'],case['replicate'])+((i['max_step_RF'],) if cap else ())


def cache_cases_serial(cases,average=False):
    cached={}
    for case in cases:
        cfg,_,starts=d.case_data(case)
        rf={int(s['id']):d.outcome(case,int(s['id'])) for s in starts}
        if len(rf)!=256 or len({int(s['id']) for s in starts})!=256:
            raise RuntimeError('Duplicate or missing ID')
        for identifier,row in rf.items():
            if row['id']!=identifier or row['replicate']!=case['replicate'] or row['seed']!=case['identity']['seed'] or row['field_sha256']!=cfg['field_sha256']:
                raise RuntimeError('RF ID/seed/field provenance differs')
            if str(identifier) not in case['outcome_overrides'] and (row['case_id']!=case['case_id'] or row['config_sha256']!=c.digest(cfg)):
                raise RuntimeError('RF configuration identity differs')
            if row['status']=='retained' and row['reached_RF']<1000-1e-7:
                raise RuntimeError('Prematurely censored retained outcome')
            if row['status']=='escaped':
                radius=math.hypot(*row['final_state'][:2])
                if row['first_exit_RF'] is None or not 0<=row['first_exit_RF']<=1000 or abs(radius-1)>1e-8:
                    raise RuntimeError('RF first-exit root invalid')
        avg={}
        if average:
            for s in starts:
                path=a.OUT / 'primary' / a.key(case) / f"outcomes/{int(s['id']):04d}.json"
                avg[int(s['id'])]=c.read_json(path)
                if avg[int(s['id'])]['config_sha256']!=c.digest(a.config(case)):
                    raise RuntimeError('Average configuration identity differs')
        if not all(r.get('complete',False) for r in rf.values()):
            raise RuntimeError(f"RF not complete: {case['case_id']}")
        cached[case['case_id']]=(case,cfg,starts,rf,avg)
    return cached


def cache_cases(cases,average=False):
    # Independent file reads overlap NTFS/antivirus latency. No integration
    # happens here, and all integrity checks are identical to the serial path.
    result={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch in pool.map(lambda case:cache_cases_serial([case],average),cases,buffersize=8):
            result.update(batch)
    return result


def select(cases,p,n,beta,g=1.,eta=1.,phase=0.,launch='fixed_centre',rep=0,cap=1/16):
    sig=(p,n if beta else None,beta,g,eta,phase,launch,rep,cap)
    return next(case for case in cases if signature(case)==sig)


def decide():
    registry=d.load();cases=registry['cases']
    relevant=[x for x in cases if set(x['groups'])&{'phase_pilot','strong_g2','strong_cap64','synthetic_main','cap64_control'}
              and x['identity']['params']['eta']==1 and x['identity']['params']['g_scale'] in (1,2)
              and x['identity']['field']['p'] in (2,4)]
    data=cache_cases(relevant)
    phase_rows=[]
    for p,n in [(2,4),(4,8)]:
        base=select(cases,p,n,.65892);b=data[base['case_id']][3]
        for phase in (math.pi/2,math.pi,3*math.pi/2):
            case=select(cases,p,n,.65892,phase=phase)
            r=data[case['case_id']][3]
            delta=100*(sum(x['status']=='retained' for x in r.values())-sum(x['status']=='retained' for x in b.values()))/256
            phase_rows.append(dict(p=p,n=n,phase_rad=phase,delta_vs_phase0_pp=delta,
                unresolved=sum(x['status'] not in KNOWN for x in list(r.values())+list(b.values()))))
    phase_decision=dict(run=any(abs(r['delta_vs_phase0_pp'])>=1 or r['unresolved'] for r in phase_rows),
        criterion='any |phase-vs-zero pilot difference|>=1 pp or unknown; same frozen remaining three scrambles',pilot_comparisons=phase_rows)
    d.frozen(d.OUT/'decisions/phase_extension.json',c.encode(phase_decision))
    strong=[]
    for p,n in [(2,4),(4,8),(4,12)]:
        row=dict(p=p,n=n,blocked=0,exits_g1=0,exits_g2=0,unresolved=0,cap64_retention_shift_g2_pp=0.)
        shift=0
        for rep in range(4):
            one=select(cases,p,n,.65892,g=1,rep=rep);two=select(cases,p,n,.65892,g=2,rep=rep)
            refined=select(cases,p,n,.65892,g=2,rep=rep,cap=1/64)
            _,_,starts,r1,_=data[one['case_id']];r2=data[two['case_id']][3];rc=data[refined['case_id']][3]
            for s in starts:
                if int(s['energetic_class'])!=1:continue
                identifier=int(s['id']);row['blocked']+=1
                row['exits_g1']+=r1[identifier]['status'] in {'escaped','initial_exit'}
                row['exits_g2']+=r2[identifier]['status'] in {'escaped','initial_exit'}
                row['unresolved']+=r1[identifier]['status'] not in KNOWN or r2[identifier]['status'] not in KNOWN
            shift+=sum(x['status']=='retained' for x in rc.values())-sum(x['status']=='retained' for x in r2.values())
        row['blocked_exit_increase_pp']=100*(row['exits_g2']-row['exits_g1'])/row['blocked']
        row['cap64_retention_shift_g2_pp']=100*shift/1024
        strong.append(row)
    g4=dict(run=not any(r['unresolved'] or r['blocked_exit_increase_pp']>1+abs(r['cap64_retention_shift_g2_pp']) for r in strong),
        criterion='no >1 pp blocked-exit degradation g1->g2 beyond g2 cap16/cap64 sensitivity; otherwise stop at g2',comparisons=strong)
    d.frozen(d.OUT/'decisions/strong_g4_conditional.json',c.encode(g4))
    print(c.encode(dict(phase_extension=phase_decision,strong_g4_conditional=g4)).decode())


def interval(values):
    v=np.asarray(values,dtype=float);mean=float(v.mean())
    half=float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/math.sqrt(len(v))) if len(v)>1 else None
    return mean,mean-half if half is not None else None,mean+half if half is not None else None


def normalized_data(active):
    """Resume aggregation from the completely written, provenance-checked
    ID table. Original first-exit root checks ran before this table was saved.
    No trajectory or statistical observation is replaced by this read cache.
    """
    path=OUT/'individual_outcomes.csv';data={}
    c.atomic_json(OUT/'normalization_resume.json',dict(input_sha256=c.sha(path),
        reason='Resume table aggregation after correcting fixed-lab registry spelling; RF/M3 integrations unchanged',
        source_sha256=c.sha(Path(__file__))))
    hashes={}
    for case in active:
        cfg,_,starts=d.case_data(case)
        data[case['case_id']]=(case,cfg,starts,{},{});hashes[case['case_id']]=c.digest(cfg)
    for row in c.read_csv(path):
        cid=row['case_id'];case,cfg,starts,rf,avg=data[cid];identifier=int(row['id'])
        if row['config_sha256']!=hashes[cid] or row['field_sha256']!=cfg['field_sha256'] or row['average_key']!=a.key(case):
            raise RuntimeError('Normalized provenance mismatch')
        if identifier in rf:raise RuntimeError('Duplicate normalized ID')
        rf[identifier]=dict(status=row['status_rf'],first_exit_RF=float(row['exit_rf']) if row['exit_rf'] else None)
        avg[identifier]=dict(centre_status=row['status_centre'],m3_status=row['status_m3'],
            centre_exit_RF=float(row['exit_centre']) if row['exit_centre'] else None,
            m3_exit_RF=float(row['exit_m3']) if row['exit_m3'] else None,
            max_energy_error_Estar=float(row['max_energy_error_Estar']) if row['max_energy_error_Estar'] else 0.,
            max_j_error=float(row['max_j_error']) if row['max_j_error'] else 0.,
            max_map_deformation_bound=float(row['max_map_deformation_bound']) if row['max_map_deformation_bound'] else 0.)
    if any(len(v[3])!=256 or set(v[3])!={int(s['id']) for s in v[2]} for v in data.values()):
        raise RuntimeError('Normalized population differs')
    return data


def paired(cases,data,p,n,beta,g,eta,launch='fixed_centre'):
    records=[];transitions=[]
    for rep in range(4):
        baseline=select(cases,p,n,0.,g,eta,launch=launch,rep=rep)
        mixture=select(cases,p,n,beta,g,eta,launch=launch,rep=rep)
        _,_,bs,br,ba=data[baseline['case_id']];_,_,ms,mr,ma=data[mixture['case_id']]
        bstarts={int(s['id']):s for s in bs};mstarts={int(s['id']):s for s in ms}
        rec=dict(replicate=rep,points=256,rescued_RF=0,lost_RF=0,unresolved_pairs=0)
        for label,field in [('RF','status'),('M3','m3_status'),('centre','centre_status')]:
            left,right=(br,mr) if label=='RF' else (ba,ma)
            nb=sum(r[field]=='retained' for r in left.values());nm=sum(r[field]=='retained' for r in right.values())
            ub=sum(r[field] not in KNOWN for r in left.values());um=sum(r[field] not in KNOWN for r in right.values())
            rec[f'delta_{label}_pp']=100*(nm-nb)/256
            rec[f'delta_{label}_lower_pp']=100*(nm-nb-ub)/256
            rec[f'delta_{label}_upper_pp']=100*(nm+um-nb)/256
        rec['delta_blocked_pp']=100*(sum(int(s['energetic_class'])==1 for s in ms)-sum(int(s['energetic_class'])==1 for s in bs))/256
        for identifier in br:
            b,m=br[identifier],mr[identifier];known=b['status'] in KNOWN and m['status'] in KNOWN
            rescue=known and b['status']!='retained' and m['status']=='retained'
            lost=known and b['status']=='retained' and m['status']!='retained'
            rec['rescued_RF']+=rescue;rec['lost_RF']+=lost;rec['unresolved_pairs']+=not known
            transitions.append(dict(p=p,n=n,beta=beta,g_scale=g,eta=eta,launch_protocol=launch,replicate=rep,id=identifier,
                baseline_case_id=baseline['case_id'],mixture_case_id=mixture['case_id'],
                RF_baseline=b['status'],RF_mixture=m['status'],rescued_RF=rescue,lost_RF=lost,
                M3_baseline=ba[identifier]['m3_status'],M3_mixture=ma[identifier]['m3_status'],
                centre_baseline=ba[identifier]['centre_status'],centre_mixture=ma[identifier]['centre_status'],
                blocked_baseline=int(bstarts[identifier]['energetic_class'])==1,
                blocked_mixture=int(mstarts[identifier]['energetic_class'])==1))
        records.append(rec)
    summary=dict(p=p,n=n,beta=beta,g_scale=g,eta=eta,launch_protocol=launch,points=1024,replicates=4,
                 rescued_RF=sum(r['rescued_RF'] for r in records),lost_RF=sum(r['lost_RF'] for r in records),
                 unresolved_pairs=sum(r['unresolved_pairs'] for r in records))
    for label in ('RF','M3','centre','blocked'):
        mean,low,high=interval([r[f'delta_{label}_pp'] for r in records])
        summary.update({f'delta_{label}_pp':mean,f'CI95_{label}_low_pp':low,f'CI95_{label}_high_pp':high})
        if label!='blocked':
            summary[f'unresolved_lower_{label}_pp']=float(np.mean([r[f'delta_{label}_lower_pp'] for r in records]))
            summary[f'unresolved_upper_{label}_pp']=float(np.mean([r[f'delta_{label}_upper_pp'] for r in records]))
    return summary,records,transitions


def analyze(resume=False):
    OUT.mkdir(parents=True,exist_ok=True)
    cases=d.load()['cases'];active=a.active_cases();data=normalized_data(active) if resume else cache_cases(active,average=True)
    summaries=[];raw=[];confusion=[];avg_unresolved=Counter();rf_unresolved=0
    maxenergy=maxj=0.;blocked_centre_violations=0;accessible_not_yet=0
    for case in active:
        cid=case['case_id'];_,cfg,starts,rf,avg=data[cid]
        i=case['identity'];f=i['field'];par=i['params'];fixed=i['launch_protocol']=='fixed_centre'
        pav=acceptance_probability(f['p'],f['n'] or f['p']+1,f['beta'],par['eta']) if fixed else None
        counts=Counter(r['status'] for r in rf.values());counts_m3=Counter(r['m3_status'] for r in avg.values())
        counts_centre=Counter(r['centre_status'] for r in avg.values())
        summary=dict(case_id=cid,p=f['p'],n=f['n'],beta=f['beta'],g_scale=par['g_scale'],g=par['g'],eta=par['eta'],
            launch_protocol=i['launch_protocol'],phase_rad=i['phase_rad'],replicate=case['replicate'],points=256,
            RF_retained=counts['retained'],RF_escaped=counts['escaped'],RF_initial_exit=counts['initial_exit'],
            RF_unresolved=sum(v for k,v in counts.items() if k not in KNOWN),
            M3_retained=counts_m3['retained'],M3_escaped=counts_m3['escaped'],M3_initial_exit=counts_m3['initial_exit'],
            M3_unresolved=sum(v for k,v in counts_m3.items() if k not in KNOWN),
            centre_retained=counts_centre['retained'],centre_escaped=counts_centre['escaped'],
            centre_initial_exit=counts_centre['initial_exit'],centre_unresolved=sum(v for k,v in counts_centre.items() if k not in KNOWN),
            blocked=sum(int(s['energetic_class'])==1 for s in starts),P_av_continuous=pav,
            sampled_blocked_fraction=sum(int(s['energetic_class'])==1 for s in starts)/256,
            RF_M3_status_disagreements=sum(rf[k]['status']!=avg[k]['m3_status'] for k in rf),
            field_sha256=cfg['field_sha256'],config_sha256=c.digest(cfg))
        summaries.append(summary);matrix=Counter()
        for s in starts:
            identifier=int(s['id']);r=rf[identifier];v=avg[identifier];cl=int(s['energetic_class'])
            maxenergy=max(maxenergy,v.get('max_energy_error_Estar',0));maxj=max(maxj,v.get('max_j_error',0))
            rf_unresolved+=r['status'] not in KNOWN
            for label in ('m3_status','centre_status'):avg_unresolved[label]+=v[label] not in KNOWN
            blocked_centre_violations+=cl==1 and v['centre_status'] in {'escaped','initial_exit'}
            accessible_not_yet+=cl==-1 and v['centre_status']=='retained'
            for predictor,prediction in [('energetic',str(cl)),('centre',v['centre_status']),('M3',v['m3_status'])]:
                matrix[(predictor,prediction,r['status'])]+=1
            raw.append(dict(case_id=cid,p=f['p'],n=f['n'],beta=f['beta'],g=par['g'],g_scale=par['g_scale'],eta=par['eta'],
                launch_protocol=i['launch_protocol'],phase_rad=i['phase_rad'],replicate=case['replicate'],seed=s['seed'],id=identifier,
                **{k:s[k] for k in ('centre_x','centre_y','centre_vx_tau','centre_vy_tau','lab_x','lab_y','lab_vx_tau','lab_vy_tau','margin_Estar','energetic_class')},
                status_rf=r['status'],exit_rf=r['first_exit_RF'],status_m3=v['m3_status'],exit_m3=v['m3_exit_RF'],
                status_centre=v['centre_status'],exit_centre=v['centre_exit_RF'],
                max_energy_error_Estar=v.get('max_energy_error_Estar'),max_j_error=v.get('max_j_error'),
                max_map_deformation_bound=v.get('max_map_deformation_bound'),backend='compiled_DOP853',
                field_sha256=cfg['field_sha256'],config_sha256=c.digest(cfg),average_key=a.key(case)))
        confusion.extend(dict(case_id=cid,predictor=k[0],prediction=k[1],status_rf=k[2],count=v) for k,v in matrix.items())
    for name,rows in [('cases',summaries),('individual_outcomes',raw),('confusion',confusion)]:
        (OUT/f'{name}.csv').write_bytes(c.csv_data(rows))
    effects=[];replicates=[];transitions=[]
    for p,n in PAIRS:
        for beta in (.25,.65892,1.):
            for g in (.5,1.):
                for eta in (.25,1.):
                    s,r,ids=paired(cases,data,p,n,beta,g,eta);effects.append(s)
                    replicates.extend(dict(p=p,n=n,beta=beta,g_scale=g,eta=eta,launch_protocol='fixed_centre',**x) for x in r)
                    transitions.extend(ids)
    for p,n in [(2,4),(4,8),(4,12)]:
        for g,launch,betas in [(2.,'fixed_centre',(.65892,1.)),(1.,'synthetic_fixed_lab',(.65892,))]:
            for beta in betas:
                s,r,ids=paired(cases,data,p,n,beta,g,1.,launch);effects.append(s)
                replicates.extend(dict(p=p,n=n,beta=beta,g_scale=g,eta=1.,launch_protocol=launch,**x) for x in r)
                transitions.extend(ids)
    for name,rows in [('paired_effects',effects),('paired_replicates',replicates),('paired_ID_transitions',transitions)]:
        (OUT/f'{name}.csv').write_bytes(c.csv_data(rows))
    # cap64 comparisons include every mandatory control, including C's addendum.
    controlcases=[x for x in cases if set(x['groups'])&{'cap64_control','strong_cap64','C_addendum_cap64'}]
    controldata=cache_cases(controlcases)
    caps=[];capids=[]
    for refined in controlcases:
        primary=next(x for x in active if signature(x,False)==signature(refined,False))
        pr=data[primary['case_id']][3];rc=controldata[refined['case_id']][3]
        delta=100*(sum(x['status']=='retained' for x in rc.values())-sum(x['status']=='retained' for x in pr.values()))/256
        caps.append(dict(primary_case_id=primary['case_id'],control_case_id=refined['case_id'],
            p=refined['identity']['field']['p'],n=refined['identity']['field']['n'],beta=refined['identity']['field']['beta'],
            g_scale=refined['identity']['params']['g_scale'],eta=refined['identity']['params']['eta'],replicate=refined['replicate'],
            net_difference_pp=delta,status_disagreements=sum(pr[k]['status']!=rc[k]['status'] for k in pr),
            unknown=sum(x['status'] not in KNOWN for x in list(pr.values())+list(rc.values()))))
        capids.extend(dict(primary_case_id=primary['case_id'],control_case_id=refined['case_id'],id=k,
            status_cap16=pr[k]['status'],status_cap64=rc[k]['status'],exit_cap16=pr[k]['first_exit_RF'],exit_cap64=rc[k]['first_exit_RF'])
            for k in pr if pr[k]['status']!=rc[k]['status'])
    (OUT/'cap64_replicates.csv').write_bytes(c.csv_data(caps))
    if capids:(OUT/'cap64_disagreement_IDs.csv').write_bytes(c.csv_data(capids))
    aggregate=defaultdict(list)
    for row in caps:aggregate[(row['p'],row['n'],row['beta'],row['g_scale'],row['eta'])].append(row)
    aggregated=[dict(p=k[0],n=k[1],beta=k[2],g_scale=k[3],eta=k[4],points=1024,
        net_difference_pp=float(np.mean([r['net_difference_pp'] for r in v])),status_disagreements=sum(r['status_disagreements'] for r in v),
        unknown=sum(r['unknown'] for r in v)) for k,v in aggregate.items()]
    (OUT/'cap64_aggregated.csv').write_bytes(c.csv_data(aggregated))
    # The t intervals describe scramble variation only; numerical error is separate.
    audit=dict(stage='D',status='ANALYZED_CONTROLS_PENDING',primary_cases=len(active),RF_outcomes=len(raw),
        main_RF_outcomes=sum(256 for x in active if 'synthetic_main' in x['groups']),
        RF_unresolved=rf_unresolved,average_unresolved=dict(avg_unresolved),
        blocked_centre_exit_violations=blocked_centre_violations,accessible_centre_not_yet_escaped=accessible_not_yet,
        max_energy_error_Estar=maxenergy,max_angular_momentum_error=maxj,
        paired_contrasts=len(effects),replicates_per_contrast=4,CI='paired independent scramble differences, Student t df=3; no IID Bernoulli CI',
        negative_effects=[r for r in effects if r['delta_RF_pp']<0],
        max_aggregated_cap64_net_pp=max(abs(r['net_difference_pp']) for r in aggregated),
        cap64_outcomes=len(controlcases)*256,
        decisions={g:c.read_json(d.OUT/f'decisions/{g}.json') for g in ('phase_extension','strong_g4_conditional')})
    c.atomic_json(OUT/'stage_D_analysis.json',audit)
    print(c.encode({k:v for k,v in audit.items() if k not in ('negative_effects','decisions')}).decode())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--decide',action='store_true');parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--resume-tables',action='store_true')
    args=parser.parse_args()
    if args.decide:decide()
    if args.analyze:analyze(args.resume_tables)
