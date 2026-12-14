"""Reproducible stage G figures, qualified claims and immutable SHA release."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import run_remaining_claims as r
c=r.c;ROOT=r.ROOT;BASE=r.BASE;OUT=r.OUT


def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    rows=c.read_csv(OUT/'analysis/survival_steps.csv')
    fig,ax=plt.subplots(figsize=(6.6,3.8),layout='constrained')
    for scheme,color in [('R','#2166ac'),('S','#b2182b'),('D','#636363')]:
        rr=[x for x in rows if x['scheme']==scheme and float(x['time_RF'])>=1]
        x=[float(y['time_RF']) for y in rr];y=[100*float(z['survival_lower']) for z in rr]
        # Add the exact value at 1 RF from the first observed event list.
        before=[v for v in rows if v['scheme']==scheme and float(v['time_RF'])<=1]
        ax.step([1]+x,[100*float(before[-1]['survival_lower'])]+y,where='post',label=scheme,color=color,lw=1.5)
    ax.set(xscale='log',xlabel='Elapsed RF periods',ylabel='Survival (%)',xlim=(1,100000),ylim=(0,100),title='Full N48 model; matched leading field; 2048 lab starts')
    ax.legend(title='Scheme',frameon=False)
    for ext in ('png','svg'):fig.savefig(folder/f'survival_actual_events.{ext}',dpi=180)
    plt.close(fig)
    rows=c.read_csv(OUT/'analysis/M3_factorial_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for ax,variant in zip(axes,('n4','full')):
        labels=[]
        for j,(p,v,e) in enumerate([(p,v,e) for p in (0,1) for v in (0,1) for e in (0,1)]):
            labels.append(f'{p}{v}{e}')
            for scheme,offset,color in [('R',-.14,'#2166ac'),('S',.14,'#b2182b')]:
                row=next(x for x in rows if x['scheme']==scheme and x['variant']==variant and int(x['position_correction'])==p and int(x['velocity_correction'])==v and int(x['lab_event'])==e)
                low=100*float(row['retention_lower']);high=100*float(row['retention_upper'])
                ax.plot([low,high],[j+offset,j+offset],color=color,lw=3,alpha=.6)
                ax.scatter(low,j+offset,color=color,s=17,label=scheme if j==0 else None)
        ax.set(yticks=range(8),yticklabels=labels,xlabel='Retention bounds (%)',title=variant,xlim=(0,100),ylabel='Position / velocity / lab event flags')
        ax.invert_yaxis();ax.legend(frameon=False,loc='upper left' if variant=='n4' else 'upper center')
    fig.suptitle('M3 factorial diagnostics; bars include domain unknowns, not sampling CIs')
    for ext in ('png','svg'):fig.savefig(folder/f'M3_factorial_bounds.{ext}',dpi=180)
    plt.close(fig)
    rows=c.read_csv(OUT/'analysis/map_summary.csv');energies=sorted({float(x['Emax_eV']) for x in rows})
    fig,axes=plt.subplots(2,2,figsize=(7.5,5.5),layout='constrained')
    for ax,energy in zip(axes.flat,energies):
        for scheme,color,marker in [('R','#2166ac','o'),('S','#b2182b','s')]:
            rr=sorted([x for x in rows if x['scheme']==scheme and float(x['Emax_eV'])==energy],key=lambda x:float(x['lambda_']))
            ax.scatter([float(x['lambda_']) for x in rr],[100*int(x['retained'])/1024 for x in rr],color=color,marker=marker,label=f'{scheme} production')
            ax.scatter([float(x['lambda_']) for x in rr],[100*int(x['old_retained'])/1024 for x in rr],color=color,marker=marker,facecolors='none',s=55,label=f'{scheme} legacy')
        ax.set(xscale='log',xlabel='Voltage scale lambda',ylabel='Retained (%)',ylim=(0,100),title=f'Emax = {energy:g} eV')
        ax.set_xlim(.22,4.6);ax.set_xticks([.25,.5,1,2,4],labels=['0.25','0.5','1','2','4']);ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0,0].legend(fontsize=7,frameon=False,ncol=2)
    fig.suptitle('Selected nodes only; full-complex dense RF vs legacy projected endpoints')
    for ext in ('png','svg'):fig.savefig(folder/f'map_selected_nodes.{ext}',dpi=180)
    plt.close(fig)


def integrity():
    tasks=[];reused=0
    for reg in r.registries():
        if any(c.sha(ROOT/k)!=v for k,v in reg['sources'].items()):raise RuntimeError('RF source changed')
        for case in reg['cases']:
            folder=OUT/'rf'/case['case_id'];cfg=c.read_json(folder/'config.json');m,U=r.model(cfg['scheme'],cfg['lambda_'],cfg['kind']=='hardware')
            import hashlib
            if hashlib.sha256(c.packed(m).tobytes()).hexdigest()!=cfg['field_sha256'] or m.coupling!=cfg['coupling'] or U!=cfg['voltage_V']:raise RuntimeError('Field identity changed')
            if c.sha(folder/'starts.csv')!=cfg['starts_sha256']:raise RuntimeError('Start payload changed')
            for i in range(1024):
                if str(i) in case['reuse']:
                    reused+=1;ref=case['reuse'][str(i)]
                    if c.sha(ROOT/ref['path'])!=ref['sha256']:raise RuntimeError('Reused source changed')
                else:tasks.append((folder/f'outcomes/{i:04d}.json',cfg,i,'rf',case['case_id']))
    import run_remaining_average as a
    reg=c.read_json(OUT/'average/registry.json')
    if any(c.sha(ROOT/k)!=v for k,v in reg['sources'].items()):raise RuntimeError('Average source changed')
    for profile,points in [('primary',1024),('control',256)]:
        for group in reg['groups']:
            folder=OUT/'average'/profile/group['name'];cfg=c.read_json(folder/'config.json')
            launches=c.read_json(OUT/'average/groups'/group['name']/'launches.json')
            if c.digest(launches)!=cfg['launches_sha256']:raise RuntimeError('Average launch changed')
            tasks.extend((folder/f'outcomes/{i:04d}.json',cfg,i,'average',None) for i in range(points))
    def check(task):
        path,cfg,i,kind,cid=task;x=c.read_json(path)
        if x['config_sha256']!=c.digest(cfg) or x['id']!=i or x['replicate']!=i//256:raise RuntimeError(f'Outcome identity: {path}')
        if kind=='rf':
            if x['field_sha256']!=cfg['field_sha256'] or x['case_id']!=cid or not x['complete'] or x['seed']!=121112+104729*(i//256):raise RuntimeError('Incomplete RF identity')
            if x['status']=='retained' and x['reached_RF']<1000-1e-7:raise RuntimeError('Premature RF censor')
            if x['status']=='escaped' and (not 0<=x['first_exit_RF']<=1000 or abs(np.linalg.norm(x['final_state'][:2])-1)>1e-7):raise RuntimeError('Invalid RF first exit')
        else:
            for event in ('centre','m3'):
                if x[event+'_status']=='retained' and x['reached_RF']<1000-1e-7:raise RuntimeError('Premature average censor')
                if x[event+'_status']=='escaped' and not 0<=x[event+'_exit_RF']<=1000:raise RuntimeError('Invalid averaged first exit')
                if x[event+'_status']=='domain_unresolved' and x[event+'_exit_RF'] is not None:raise RuntimeError('Unknown assigned physical event')
        return kind
    from collections import Counter
    with ThreadPoolExecutor(max_workers=8) as pool:counts=Counter(pool.map(check,tasks))
    value=dict(status='PASS',new_RF_outcomes=counts['rf'],reused_RF_references=reused,average_outcomes=counts['average'],
        config_field_start_ID_seed_and_event_integrity=True)
    r.f.frozen(OUT/'analysis/outcome_integrity.json',value);print(value,flush=True)


def audit():
    m3=c.read_json(OUT/'analysis/M3_inventory.json');decision=c.read_json(OUT/'analysis/map_extension_decision.json')
    if m3['extension_required']:raise RuntimeError('Unfinished M3 control expansion')
    if decision['additional_nodes']:raise RuntimeError('Unfinished map neighbour expansion')
    m=c.read_csv(OUT/'analysis/M3_factorial_summary.csv');nodes={x['node'] for x in c.read_csv(OUT/'analysis/map_summary.csv')}
    sur=c.read_json(OUT/'analysis/survival_audit.json')
    claims=[
        dict(claim_id='G_M3_factorial',status='QUALIFIED_DIAGNOSTIC',evidence='M3_factorial_summary.csv; M3_numerical_controls.csv',
            retained_claim='Full factorial launch/event diagnostic of leading full-complex average, with explicit domain bounds.',
            limitation='S full has large unresolved domain subset; equal net known retention does not validate RF prediction. Partial flag combinations diagnostic only.'),
        dict(claim_id='G_selected_map_nodes',status='VALIDATED_NODES_ONLY',evidence='map_summary.csv; map_paired_effects.csv; map_extension_decision.json',
            retained_claim=f'{len(nodes)} selected nodes calculated with production full-complex dense RF.',
            limitation='Other legacy nodes remain projected/Yoshida endpoint exploratory context. Comparison also includes archived binary/text start rounding. No validated full production map claimed.'),
        dict(claim_id='G_finite_time_survival',status='SUPPORTED_WITH_MODEL_LIMITS',evidence='survival_steps.csv; survival_horizons.csv; survival_checkpoints.csv',
            retained_claim='Step survival through 100000 RF reconstructed from actual first exits, with right censoring separated.',
            limitation='Frozen finite-horizon N48 lab cohort; not infinite-time trapping, native-P4 convergence of individual fates, or a new mass long run.'),
        dict(claim_id='G_conditional_late_loss',status='SUPPORTED_WITH_MODEL_LIMITS',evidence='survival_late_losses.csv',
            retained_claim='Late loss among the 1775 R and 467 S survivors at 1000 RF; delete-one-scramble jackknife over eight.',
            limitation='Conditional finite-time quantity. Nested horizons are not independent samples; no universal asymptotic tail fit.'),
        dict(claim_id='G_hardware_equal250',status='QUALIFIED_SUPPLEMENTARY_CONTROL',evidence='hardware_250V.csv; hardware_250V_paired.csv',
            retained_claim='Descriptive 250 V R/S/D retention with continuous events, exact saved couplings and common 1024 lab IDs.',
            limitation='Different multipole fields and pseudopotential depths. No general R superiority over D, matched-leading equivalence or independently native-validated D effect inferred.')]
    r.f.frozen(OUT/'analysis/claims_audit_stage_G.csv',c.csv_data(claims))
    # Verify the reused source and all used D code against the frozen D manifest,
    # without rehashing unrelated hundreds of thousands of D trajectory files.
    parentD=c.read_json(BASE/'synthetic/MANIFEST_SHA256_stage_D.json')
    used=['src/three_phase_trap/native/synthetic_average.cpp','outputs/article_control_study/v6/build/dop853_table.h']
    checked={}
    for key in used:
        if key in parentD:
            if c.sha(ROOT/key)!=parentD[key]['sha256']:raise RuntimeError('Frozen D dependency changed')
            checked[key]='matches_D_manifest'
        else:checked[key]='hash recorded in G dependency inventory'
    rf_cases=[x for reg in r.registries() for x in reg['cases']]
    average=c.read_json(OUT/'average/registry.json')
    value=dict(stage='G',status='PASS_WITH_CLAIM_LIMITS',new_RF=sum(1024-len(x['reuse']) for x in rf_cases),reused_RF=sum(len(x['reuse']) for x in rf_cases),
        new_average_primary=average['unique_integrations'],new_average_controls=3072,factorial_label_outcomes=32768,selected_map_nodes=len(nodes),
        new_long_RF=0,new_FEM=0,survival_files=sur['files'],survival_checkpoints=sur['actual_checkpoint_rows'],survival_unresolved=sur['unresolved'],
        map_expansion=decision,M3_status='Diagnostics with explicit unknown bounds; no complete RF agreement claim',
        D_dependencies=checked,parent_manifests={key:c.sha(BASE/path) for key,path in [('A','MANIFEST_SHA256.json'),('B','analysis/theory/MANIFEST_SHA256_theory.json'),
            ('C','pilot/MANIFEST_SHA256_stage_C.json'),('D','synthetic/MANIFEST_SHA256_stage_D.json'),('E','geometry_fem/MANIFEST_SHA256_stage_E.json'),('F','ablation_replication/MANIFEST_SHA256_stage_F.json')]},
        tests='tests/test_remaining_claims_v5.py; see checks.json',limitations=[x['limitation'] for x in claims],
        completed_scope='G only; manuscript, final article numbers and portable Overleaf package remain H')
    r.f.frozen(OUT/'analysis/stage_G_audit.json',value);print(c.encode(value).decode())


def paths():
    found=set(OUT.rglob('*'));extra=[ROOT/'src/three_phase_trap/native/remaining_average.cpp',ROOT/'tests/test_remaining_claims_v5.py',
        *[(ROOT/'scripts/pra_counterrotating_multipoles')/x for x in ('run_remaining_claims.py','derive_remaining_average.py','run_remaining_average.py','analyze_remaining_claims.py','finalize_remaining_claims.py','RUN_REMAINING_CLAIMS.md')]]
    dependencies=[ROOT/x['path'] for x in c.read_csv(OUT/'analysis/long_source_inventory.csv')]
    dependencies += [r.f.OLD/f'trajectories/{scheme}_{variant}_{i:04d}.json' for scheme in 'RS' for variant in ('n4','full') for i in range(1024)]
    dependencies += [r.V3/x for x in ('starts.csv','starts.bin','design.csv','scan_summary.csv','average.py') if (r.V3/x).exists()]
    dependencies += list(r.V3.glob('rf_64_*_*.csv'))
    dependencies += [ROOT/x for x in ('src/three_phase_trap/native/synthetic_average.cpp','src/three_phase_trap/counterrotating.py','src/three_phase_trap/compiled_acceptance.py',
        'outputs/article_control_study/v6/build/dop853_n48.dll','outputs/article_control_study/v6/build/dop853_table.h','scripts/run_long_time_confinement.py',
        'outputs/long_time_confinement/v1/matched_h50_cap16_N100000/config.json','outputs/long_time_confinement/v1/ablation_h50_cap16_N1000/config.json',
        'outputs/long_time_confinement/v1/source_archive/starts_p8.csv','outputs/pra_counterrotating_multipoles/v5/map_nodes.csv',
        'outputs/pra_counterrotating_multipoles/v5/fields/legacy_fields.json','outputs/pra_counterrotating_multipoles/v5/configs/protocol.json')]
    dependencies += [ROOT/'outputs/geometry_mechanism/geometry_mechanism_v2/average.py',r.V3/'M2_M3_vs_DOP853.csv']
    dependencies += [ROOT/key for reg in r.registries() for key in reg['sources']]
    dependencies += [ROOT/x['source'] for key,x in c.read_json(BASE/'fields/legacy_fields.json').items() if key in {'P4_h50_R_n4','P4_h50_R_full','P4_h50_S_n4','P4_h50_S_full','P4_h50_D_full'}]
    dependencies += [BASE/x for x in ('MANIFEST_SHA256.json','analysis/theory/MANIFEST_SHA256_theory.json','pilot/MANIFEST_SHA256_stage_C.json',
        'synthetic/MANIFEST_SHA256_stage_D.json','geometry_fem/MANIFEST_SHA256_stage_E.json','ablation_replication/MANIFEST_SHA256_stage_F.json')]
    return sorted(p for p in found.union(extra,dependencies) if p.is_file() and p.name!='MANIFEST_SHA256_stage_G.json' and '__pycache__' not in p.parts and not p.name.endswith('.tmp'))


def manifest(verify=False):
    path=OUT/'MANIFEST_SHA256_stage_G.json'
    def item(p):return p.relative_to(ROOT).as_posix(),dict(bytes=p.stat().st_size,sha256=c.sha(p))
    with ThreadPoolExecutor(max_workers=8) as pool:actual=dict(pool.map(item,paths()))
    if verify:
        old=c.read_json(path)
        if actual!=old:raise RuntimeError('G manifest mismatch: missing, changed or additional files')
    else:r.f.frozen(path,actual)
    print(dict(status='PASS',manifest_files=len(actual),manifest_sha256=c.sha(path)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--figures',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--integrity',action='store_true');p.add_argument('--manifest',action='store_true');p.add_argument('--verify',action='store_true');args=p.parse_args()
    if args.figures:figures()
    if args.audit:audit()
    if args.integrity:integrity()
    if args.manifest or args.verify:manifest(args.verify)
