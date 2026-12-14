"""Stage D figures, numerical qualification, delivery audit and manifest."""
import argparse
import csv
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analyze_synthetic as s
import run_synthetic as d
c=d.c
OUT=d.OUT/'analysis'


def figures():
    cases=c.read_csv(OUT/'cases.csv');effects=c.read_csv(OUT/'paired_effects.csv')
    folder=d.OUT/'figures';folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for eta in (.25,1.):
        fig,axes=plt.subplots(2,3,figsize=(11.5,6.6),sharex=True,sharey=True,layout='constrained')
        for ax,(p,n) in zip(axes.flat,s.PAIRS):
            vals={k:[] for k in ('rf','m3','centre','pav','low','high')}
            betas=[0.,.25,.65892,1.]
            for beta in betas:
                rows=[r for r in cases if int(r['p'])==p and r['n']==(str(n) if beta else '') and float(r['beta'])==beta
                      and float(r['g_scale'])==1 and float(r['eta'])==eta and float(r['phase_rad'])==0 and r['launch_protocol']=='fixed_centre']
                assert len(rows)==4
                mean,low,high=s.interval([100*int(r['RF_retained'])/256 for r in rows])
                vals['rf'].append(mean);vals['low'].append(mean-low);vals['high'].append(high-mean)
                for label,col in [('m3','M3_retained'),('centre','centre_retained')]:vals[label].append(100*sum(int(r[col]) for r in rows)/1024)
                vals['pav'].append(100*float(rows[0]['P_av_continuous']))
            ax.plot(betas,vals['pav'],'-',color='black',lw=1.5,label='Continuous $P_{av}$')
            ax.plot(betas,vals['centre'],'--',color='.55',label='Finite-time centre')
            ax.plot(betas,vals['m3'],'s-',color='#db7b2b',ms=4,label='M3 lab first exit')
            ax.errorbar(betas,vals['rf'],yerr=[vals['low'],vals['high']],fmt='o-',color='#2474a6',capsize=3,ms=4,label='Full RF, 95% scramble CI')
            ax.set_title(f'$(p,n)=({p},{n})$');ax.grid(alpha=.2);ax.set_xticks(betas,['0','.25','.659','1'])
            ax.set_ylim((60 if eta==1 else 94),101)
        for ax in axes[-1]:ax.set_xlabel(r'$\beta$')
        for ax in axes[:,0]:ax.set_ylabel('Retained / blocked (%)')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncols=4,frameon=False)
        fig.suptitle(f'Fixed centre; g/g_ref=1; eta={eta:g}; 1000 RF periods; 4 scrambles x 256 starts')
        stem=folder/f'main_eta_{str(eta).replace(".","p")}'
        fig.savefig(stem.with_suffix('.png'),dpi=180);fig.savefig(stem.with_suffix('.svg'));plt.close(fig)
    columns=[(beta,g,eta) for beta in (.25,.65892,1.) for g in (.5,1.) for eta in (.25,1.)]
    grid=np.array([[float(next(r for r in effects if int(r['p'])==p and int(r['n'])==n and float(r['beta'])==b and float(r['g_scale'])==g and float(r['eta'])==eta and r['launch_protocol']=='fixed_centre')['delta_RF_pp']) for b,g,eta in columns] for p,n in s.PAIRS])
    fig,ax=plt.subplots(figsize=(13,4.6),layout='constrained');bound=max(abs(grid.min()),abs(grid.max()))
    im=ax.imshow(grid,cmap='RdBu',vmin=-bound,vmax=bound,aspect='auto')
    ax.set_yticks(range(6),[f'({p},{n})' for p,n in s.PAIRS])
    ax.set_xticks(range(len(columns)),[f'b={b:g}\ng={g:g}, e={eta:g}' for b,g,eta in columns],fontsize=8)
    for (i,j),value in np.ndenumerate(grid):ax.text(j,i,f'{value:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(value)>bound*.55 else 'black')
    ax.set_title('Paired full-RF retention change: mixture minus pure leading field (percentage points)')
    fig.colorbar(im,ax=ax,label='Percentage points');fig.savefig(folder/'paired_effects.png',dpi=180);fig.savefig(folder/'paired_effects.svg');plt.close(fig)


def qualify():
    mandatory=c.read_csv(OUT/'cap64_aggregated.csv');extra=c.read_csv(d.OUT/'rf_addendum/cap64_aggregated.csv')
    sensitivity={}
    for r in mandatory+extra:
        key=(int(r['p']),int(r['n']) if r['n'] else None,float(r['beta']),float(r['g_scale']),float(r['eta']),r.get('launch_protocol','fixed_centre'))
        sensitivity[key]=abs(float(r['net_difference_pp']))
    effects=c.read_csv(OUT/'paired_effects.csv');qualified=[]
    for r in effects:
        p,n=int(r['p']),int(r['n']);beta=float(r['beta']);g=float(r['g_scale']);eta=float(r['eta']);launch=r['launch_protocol']
        baseline=sensitivity.get((p,None,0.,g,eta,launch));mixture=sensitivity.get((p,n,beta,g,eta,launch))
        numeric=baseline+mixture if baseline is not None and mixture is not None else None
        delta=float(r['delta_RF_pp']);lo=float(r['CI95_RF_low_pp']);hi=float(r['CI95_RF_high_pp'])
        ci_zero=lo<=0<=hi;small=numeric is not None and abs(delta)<=numeric
        below_control_resolution=numeric is None and abs(delta)<=1.
        label='unresolved_scramble' if ci_zero else 'unresolved_numerical' if small else 'unresolved_below_control_resolution' if below_control_resolution else 'positive' if delta>0 else 'negative'
        qualified.append(dict(r,cap64_baseline_shift_abs_pp=baseline,cap64_mixture_shift_abs_pp=mixture,
            conservative_paired_cap_shift_pp=numeric,interpretation=label,
            numerical_scope='full cap64 population' if numeric is not None else 'base backend gates and specified controls; no full cap64 panel for this contrast',
            CI_scope='pointwise 95% paired Student-t across four scrambles; 81 contrasts, no multiplicity correction'))
    (OUT/'paired_effects_qualified.csv').write_bytes(c.csv_data(qualified))
    main=c.read_json(OUT/'stage_D_analysis.json');av=c.read_json(d.OUT/'average_controls/audit.json')
    add=c.read_json(d.OUT/'rf_addendum/audit.json');paths=c.read_json(d.OUT/'path_diagnostics/audit.json')
    tests=c.read_json(OUT/'tests.json');qc=c.read_json(OUT/'figure_QC.json')
    launch=c.read_json(d.OUT/'launch/audit.json')
    rf_receipts=[c.read_json(p) for p in sorted(d.OUT.glob('execution_RF_*.json'))]
    avg_receipts=[c.read_json(p) for p in sorted((d.OUT/'average').glob('execution_*.json'))]
    raw_counts=Counter();margin_drift_uncertain=0;worst_margin_drift_ratio=0.
    with (OUT/'individual_outcomes.csv').open(encoding='utf-8',newline='') as stream:
        for r in csv.DictReader(stream):
            raw_counts['RF_'+r['status_rf']]+=1;raw_counts['M3_'+r['status_m3']]+=1
            raw_counts['centre_'+r['status_centre']]+=1
            raw_counts['RF_M3_disagreements']+=r['status_rf']!=r['status_m3']
            if r['margin_Estar'] and r['max_energy_error_Estar'] and r['max_j_error']:
                mu=abs(float(r['margin_Estar']));dj=float(r['max_j_error'])
                j=(float(r['centre_x'])*float(r['centre_vy_tau'])-float(r['centre_y'])*float(r['centre_vx_tau']))/float(r['g'])
                drift=float(r['max_energy_error_Estar'])+2*abs(j)*dj+dj*dj
                margin_drift_uncertain+=mu<=drift
                if mu>0:worst_margin_drift_ratio=max(worst_margin_drift_ratio,drift/mu)
    cases=d.load()['cases'];conditional=c.read_json(d.OUT/'decisions/phase_extension.json')['run']
    phases=[];phase_replicates=[];case_rows=c.read_csv(OUT/'cases.csv')
    for p,n in [(2,4),(4,8)]:
        for phase in (0.,math.pi/2,math.pi,3*math.pi/2):
            rows=[r for r in case_rows if int(r['p'])==p and r['n']==str(n) and float(r['beta'])==.65892 and float(r['g_scale'])==1 and float(r['eta'])==1 and float(r['phase_rad'])==phase and r['launch_protocol']=='fixed_centre']
            if not conditional:rows=[r for r in rows if int(r['replicate'])==0]
            differences=[]
            for r in rows:
                base=next(x for x in case_rows if int(x['p'])==p and x['n']==str(n) and float(x['beta'])==.65892
                    and float(x['g_scale'])==1 and float(x['eta'])==1 and float(x['phase_rad'])==0
                    and x['launch_protocol']=='fixed_centre' and x['replicate']==r['replicate'])
                delta=100*(int(r['RF_retained'])-int(base['RF_retained']))/256;differences.append(delta)
                phase_replicates.append(dict(p=p,n=n,phase_rad=phase,replicate=r['replicate'],delta_vs_phase0_pp=delta))
            mean,low,high=s.interval(differences)
            phases.append(dict(p=p,n=n,phase_rad=phase,points=len(rows)*256,replicates=len(rows),
                retained=sum(int(r['RF_retained']) for r in rows),M3_retained=sum(int(r['M3_retained']) for r in rows),
                delta_vs_phase0_pp=mean,CI95_low_pp=low,CI95_high_pp=high,
                CI_scope='descriptive after pilot-triggered extension including pilot; not unconditional confirmatory coverage'))
    (OUT/'phase_results.csv').write_bytes(c.csv_data(phases))
    (OUT/'phase_replicates.csv').write_bytes(c.csv_data(phase_replicates))
    # Confusion denominators are kept within each physical regime, rather
    # than treating the pooled grid as one physical launch distribution.
    bycid={r['case_id']:r for r in case_rows};regimes=defaultdict(list);matrices=defaultdict(Counter)
    for r in case_rows:
        k=tuple(r[x] for x in ('p','n','beta','g_scale','eta','launch_protocol','phase_rad'));regimes[k].append(r)
    for r in c.read_csv(OUT/'confusion.csv'):
        base=bycid[r['case_id']];k=tuple(base[x] for x in ('p','n','beta','g_scale','eta','launch_protocol','phase_rad'))
        matrices[k][(r['predictor'],r['prediction'],r['status_rf'])]+=int(r['count'])
    comparisons=[]
    for k,rows in regimes.items():
        matrix=matrices[k];blocked=sum(int(r['blocked']) for r in rows)
        blocked_exit=sum(matrix[('energetic','1',status)] for status in ('escaped','initial_exit'))
        false_retention=sum(matrix[('M3','retained',status)] for status in ('escaped','initial_exit'))
        false_escape=sum(matrix[('M3',status,'retained')] for status in ('escaped','initial_exit'))
        comparisons.append(dict(zip(('p','n','beta','g_scale','eta','launch_protocol','phase_rad'),k),
            points=len(rows)*256,blocked=blocked,blocked_RF_exits=blocked_exit,
            blocked_RF_exit_fraction=blocked_exit/blocked if blocked else None,
            accessible_RF_retained=matrix[('energetic','-1','retained')],
            RF_retained=sum(int(r['RF_retained']) for r in rows),M3_retained=sum(int(r['M3_retained']) for r in rows),
            centre_retained=sum(int(r['centre_retained']) for r in rows),
            M3_false_retention_vs_RF=false_retention,M3_false_escape_vs_RF=false_escape,
            RF_M3_status_disagreements=sum(int(r['RF_M3_status_disagreements']) for r in rows)))
    (OUT/'model_comparison_by_regime.csv').write_bytes(c.csv_data(comparisons))
    # Actual run count differs from requested row count because aliases and C
    # reuse are explicit. Sum only receipts for newly computed RF trajectories.
    checks=dict(RF_complete=main['RF_unresolved']==0,M3_complete=not any(main['average_unresolved'].values()),
        theory_vs_centre=main['blocked_centre_exit_violations']==0,average_controls=av['status']=='PASS',
        supplemental_RF_controls=add['status']=='PASS_WITH_TRAJECTORY_LIMITS',path_diagnostics=paths['status']=='PASS',
        mandatory_RF_net_target=main['max_aggregated_cap64_net_pp']<=1.,margin_resolved_against_integral_drift=margin_drift_uncertain==0,
        tests=tests['status']=='PASS',figure_QC=qc['status']=='PASS',launch=launch['status']=='PASS')
    status='PASS_WITH_LIMITS' if all(checks.values()) else 'COMPLETE_WITH_UNRESOLVED_NUMERICS'
    audit=dict(main,status=status,checks=checks,
        RF_new_outcomes=sum(r['new_jobs'] for r in rf_receipts)+add['new_RF_outcomes'],
        RF_reused_C_primary=5632,RF_reused_C_controls=536,
        averaged_primary_outcomes=sum(r['new_jobs'] for r in avg_receipts),averaged_half_step_outcomes=av['half_step_outcomes'],
        RF_execution_wall_seconds=sum(r['wall_seconds'] for r in rf_receipts)+add['wall_seconds'],
        average_execution_wall_seconds=sum(r['wall_seconds'] for r in avg_receipts),
        qualified_effect_counts=dict(Counter(r['interpretation'] for r in qualified)),
        outcome_counts=dict(raw_counts),margin_drift_uncertain=margin_drift_uncertain,worst_integral_drift_to_margin_ratio=worst_margin_drift_ratio,
        independent_validation=av,supplemental_RF=add,
        tests=tests,figure_QC=qc,launch=launch,
        limitations=['pointwise four-scramble intervals, no simultaneous familywise inference',
                    'phase intervals descriptive after pilot-triggered extension including pilot',
                    'small effects comparable to cap sensitivity remain unresolved',
                    'formal leading M3 reconstruction; agreement with RF is measured, not required',
                    'finite-time retention, energetic blocking and laboratory RF first exit are distinct',
                    'synthetic prescribed two-helicity fields; real-device FEM validation remains E/F',
                    'cap16 individual long-time phase-space endpoints are not generally converged'])
    c.atomic_json(OUT/'stage_D_audit.json',audit)
    print(c.encode({k:v for k,v in audit.items() if k not in ('negative_effects','decisions','independent_validation','supplemental_RF')}).decode())


def manifest():
    files=[p for p in d.OUT.rglob('*') if p.is_file() and p.name!='MANIFEST_SHA256_stage_D.json' and not p.name.endswith('.tmp')]
    files.extend(d.ROOT/f'scripts/pra_counterrotating_multipoles/{n}' for n in ('run_synthetic.py','averaged_synthetic.py','analyze_synthetic.py','validate_synthetic.py','supplement_synthetic.py','synthetic_path_diagnostics.py','audit_synthetic_launch.py','finalize_synthetic.py','RUN_SYNTHETIC.md'))
    files.extend([d.ROOT/'src/three_phase_trap/native/synthetic_average.cpp',d.ROOT/'tests/test_counterrotating_synthetic.py'])
    def entry(p):return p.relative_to(d.ROOT).as_posix(),dict(sha256=c.sha(p),bytes=p.stat().st_size)
    with ThreadPoolExecutor(max_workers=8) as pool:
        value=dict(pool.map(entry,sorted(set(files)),buffersize=32))
    c.atomic_json(d.OUT/'MANIFEST_SHA256_stage_D.json',value);print(f'Frozen D manifest: {len(value)} files')


def verify():
    value=c.read_json(d.OUT/'MANIFEST_SHA256_stage_D.json')
    def check(item):
        name,row=item
        path=(d.ROOT/name).resolve()
        if not path.is_relative_to(d.ROOT.resolve()) or c.sha(path)!=row['sha256']:
            raise RuntimeError(f'Delivery changed: {name}')
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(check,value.items(),buffersize=32):pass
    print(c.encode(dict(status='PASS',manifest_files=len(value))).decode())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--figures',action='store_true');parser.add_argument('--qualify',action='store_true')
    parser.add_argument('--freeze',action='store_true');parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    if args.figures:figures()
    if args.qualify:qualify()
    if args.freeze:manifest()
    if args.verify:verify()
