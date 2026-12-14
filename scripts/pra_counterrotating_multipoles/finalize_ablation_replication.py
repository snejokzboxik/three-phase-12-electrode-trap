"""Stage F numerical qualification, figures, frozen delivery and provenance."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
import math
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_ablation_replication as r
from analyze_ablation_replication import CONTRASTS
f=r.f;c=f.c
OUT=f.OUT/'analysis'


def control_effects():
    replicas=c.read_csv(f.OUT/'controls/replicates.csv');aggregates=c.read_csv(f.OUT/'controls/aggregated.csv')
    field={(x['scheme'],x['variant'],x['profile']):x for x in aggregates}
    byrep={(x['scheme'],x['variant'],x['profile'],int(x['replicate'])):x for x in replicas}
    effects=[]
    for name,st,vt,sb,vb in CONTRASTS:
        for profile in ('h50_cap64','h35_cap16'):
            rt={k[3] for k in byrep if k[:3]==(st,vt,profile)};rb={k[3] for k in byrep if k[:3]==(sb,vb,profile)}
            common=sorted(rt&rb)
            shifts=[float(byrep[(st,vt,profile,rep)]['net_shift_pp'])-float(byrep[(sb,vb,profile,rep)]['net_shift_pp']) for rep in common]
            treatment=field[(st,vt,profile)];baseline=field[(sb,vb,profile)]
            budget=abs(float(treatment['net_shift_pp']))+abs(float(baseline['net_shift_pp']))
            effects.append(dict(contrast=name,profile=profile,common_replicates=len(common),common_points=256*len(common),
                paired_net_shift_pp=float(np.mean(shifts)),max_replica_paired_shift_pp=max(abs(x) for x in shifts),
                treatment_net_shift_pp=treatment['net_shift_pp'],baseline_net_shift_pp=baseline['net_shift_pp'],
                conservative_control_scale_pp=budget,
                unresolved=int(treatment['unresolved'])+int(baseline['unresolved']),
                scope='empirical shift on declared control scrambles; sum of absolute net field shifts is a sensitivity scale, not a rigorous global error bound'))
    (OUT/'numerical_effect_sensitivity.csv').write_bytes(c.csv_data(effects))
    return effects


def qualify():
    effects=control_effects();rows=c.read_csv(OUT/'paired_effects.csv');qualified=[]
    for row in rows:
        relevant=[x for x in effects if x['contrast']==row['contrast']]
        scale=max(float(x['conservative_control_scale_pp']) for x in relevant)
        unresolved=int(row['unresolved_pairs'])+sum(x['unresolved'] for x in relevant)
        if unresolved:label='unresolved_trajectories'
        else:
            low,high=float(row['CI95_low_pp']),float(row['CI95_high_pp'])
            if low<=0<=high:label='unresolved_sampling'
            elif low>0:label='positive_in_tested_profiles' if low>scale else 'unresolved_numerical'
            else:label='negative_in_tested_profiles' if -high>scale else 'unresolved_numerical'
        cohort=row['cohort']
        scope='independent prespecified 12-new replication' if cohort=='independent_new_12' else 'pooled descriptive estimate including original exploratory data' if cohort=='combined_16' else 'original exploratory reference'
        qualified.append(dict(row,numerical_control_scale_pp=scale,numerical_scope=relevant[0]['scope'],interpretation=label,
                              cohort_interpretation=scope,equivalence_claim=False))
    (OUT/'paired_effects_qualified.csv').write_bytes(c.csv_data(qualified))
    primary=next(x for x in qualified if x['contrast']=='R_two_minus_n4' and x['cohort']=='independent_new_12')
    old=next(x for x in qualified if x['contrast']=='R_two_minus_n4' and x['cohort']=='original_4')
    combined=next(x for x in qualified if x['contrast']=='R_two_minus_n4' and x['cohort']=='combined_16')
    c.atomic_json(OUT/'replication_conclusion.json',dict(primary_independent=primary,original_reference=old,combined_descriptive=combined,
        point_estimate_change_new_minus_original_pp=float(primary['delta_pp'])-float(old['delta_pp']) if primary['delta_pp'] and old['delta_pp'] else None,
        fixed_stopping_rule=True,all_8_fields_fixed_4096=True,equivalence_claim=False,
        caveat='Pointwise intervals; numerical profile shifts remain separate. Only the new 12 provide independent replication of the historically selected main effect.'))


def figures():
    rows=c.read_csv(OUT/'paired_effects.csv');summary=c.read_csv(OUT/'field_summary.csv')
    folder=f.OUT/'figures';folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,5.1),layout='constrained')
    for scheme,color in [('R','#2474a6'),('S','#db7b2b')]:
        for cohort,offset,marker,fill in [('combined_16',-.06,'o',True),('independent_new_12',.06,'s',False)]:
            selected=[next(x for x in summary if x['scheme']==scheme and x['variant']==variant and x['cohort']==cohort) for variant in f.VARIANTS]
            y=np.array([float(x['retention_pct']) for x in selected]);low=np.array([float(x['CI95_low_pct']) for x in selected]);high=np.array([float(x['CI95_high_pct']) for x in selected])
            axes[0].errorbar(np.arange(4)+offset,y,yerr=[y-low,high-y],fmt=marker,color=color,mfc=color if fill else 'white',capsize=3,
                             label=f'{scheme}: {"all 16" if cohort=="combined_16" else "new 12"}')
    axes[0].set(xticks=range(4),xticklabels=['n4','n4+n8','full','full - n8'],ylabel='Retained (%)',ylim=(0,100),title='1000 RF periods; fixed laboratory launch')
    selected=['R_two_minus_n4','R_full_minus_no8','S_two_minus_n4','S_full_minus_no8','R_minus_S_full']
    labels=['R: two-mode - n4','R: full - no8','S: two-mode - n4','S: full - no8','Full: R - S']
    for cohort,offset,color,marker,label in [('original_4',-.22,'.6','x','Original 4 (reference)'),('independent_new_12',0,'#2474a6','o','Independent new 12'),('combined_16',.22,'#db7b2b','s','Combined 16')]:
        values=[next(r for r in rows if r['contrast']==name and r['cohort']==cohort) for name in selected]
        x=np.array([float(v['delta_pp']) for v in values]);lo=np.array([float(v['CI95_low_pp']) for v in values]);hi=np.array([float(v['CI95_high_pp']) for v in values])
        axes[1].errorbar(x,np.arange(5)+offset,xerr=[x-lo,hi-x],fmt=marker,color=color,ms=4,capsize=3,label=label)
    axes[1].axvline(0,color='.35',lw=1);axes[1].set(yticks=range(5),yticklabels=labels,xlabel='Paired retention change (percentage points)',title='Pointwise 95% CI over independent scrambles');axes[1].invert_yaxis()
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
    fig.savefig(folder/'ablation_replication.png',dpi=180);fig.savefig(folder/'ablation_replication.svg');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.0),layout='constrained')
    for ax,scheme in zip(axes,'RS'):
        subset=[next(r for r in rows if r['contrast']==f'{scheme}_full_minus_two' and r['cohort']==cohort) for cohort in ('original_4','independent_new_12','combined_16')]
        x=np.array([float(v['delta_pp']) for v in subset]);lo=np.array([float(v['CI95_low_pp']) for v in subset]);hi=np.array([float(v['CI95_high_pp']) for v in subset])
        ax.errorbar(x,range(3),xerr=[x-lo,hi-x],fmt='o',color='#437b44',capsize=4)
        ax.set(yticks=range(3),yticklabels=['Original 4','New 12','Combined 16'],xlabel='Full minus two-mode (percentage points)',title=f'{scheme}: pointwise 95% paired CI');ax.invert_yaxis();ax.axvline(0,color='.4',lw=1);ax.grid(alpha=.2)
    fig.suptitle('No equivalence test or equivalence margin was specified',fontsize=12)
    fig.savefig(folder/'full_minus_two_mode.png',dpi=180);fig.savefig(folder/'full_minus_two_mode.svg');plt.close(fig)


def audit():
    primary=c.read_json(OUT/'primary_audit.json');numeric=c.read_json(f.OUT/'controls/audit.json')
    tests=c.read_json(OUT/'tests.json');qc=c.read_json(OUT/'figure_QC.json');parents=c.read_json(OUT/'parent_integrity.json')
    reg=r.load();conclusion=c.read_json(OUT/'replication_conclusion.json')
    rows=c.read_csv(OUT/'paired_effects_qualified.csv');summary=c.read_csv(OUT/'field_summary.csv')
    config=c.read_json(f.OLD/'config.json')
    producer_same=c.sha(f.ROOT/'scripts/run_long_time_confinement.py')==config['source_sha256']
    checks=dict(fixed_16_all_eight=primary['primary_outcomes']==32768 and all(int(x['points'])==4096 and int(x['replicates'])==16 for x in summary if x['cohort']=='combined_16'),
        independent_new_12=primary['new_independent_outcomes']==24576 and primary['independent_new_replicates']==12,
        exact_reuse=primary['reused_original_outcomes']==8192 and producer_same,
        primary_resolved=primary['unknown']==0,numerical_controls_complete=numeric['extension_complete'],numerical_control_target=numeric['status']=='PASS_WITH_TRAJECTORY_LIMITS',
        no_equivalence_claim=all(x['equivalence_claim']=='False' for x in rows),parent_integrity=all(x['verified'] for x in parents.values()),
        tests=tests['status']=='PASS',figure_QC=qc['status']=='PASS')
    executions=[c.read_json(p) for p in sorted(f.OUT.glob('execution_*.json'))]
    control_exec=[c.read_json(p) for p in sorted((f.OUT/'controls').glob('execution_*.json'))]
    result=dict(stage='F',status='PASS_WITH_PROFILE_LIMITS' if all(checks.values()) else 'COMPLETE_WITH_UNRESOLVED_LIMITS',checks=checks,
        primary=primary,numerical_control=numeric,primary_replication=conclusion,
        new_primary_RF=sum(x['new_jobs'] for x in executions),reused_primary_RF=8192,new_control_RF=sum(x['new_jobs'] for x in control_exec),
        primary_execution_wall_seconds=sum(x['wall_seconds'] for x in executions),control_execution_wall_seconds=sum(x['wall_seconds'] for x in control_exec),
        independent_qualifications=dict(Counter(x['interpretation'] for x in rows if x['cohort']=='independent_new_12')),
        tests=tests,figure_QC=qc,environment=dict(python=platform.python_version(),packages={name:version(name) for name in ('numpy','scipy')},RF_workers=4),
        assumptions=['Common frozen full-complex N48 FEM fields; R=250 V, S=sqrt(2)*250 V, phase0, 1000 RF periods, fixed lab states.',
                     'New 12 scrambles are independent of original four and historical/holdout seeds; identical integer IDs in other cohorts do not identify the same starts.',
                     'Combined-16 CI is descriptive and includes the exploratory original data; independent new-12 result is shown separately.',
                     'Numerical shifts are separate empirical controls, not added to statistical CI or promoted to rigorous global error bounds.',
                     'Native-P4 individual fate sensitivity found in E remains a limitation; no exact-fate or all-trajectory convergence claim.',
                     'A CI containing zero does not establish full/two-mode equivalence; no equivalence test was designed.'],
        source_sha256=c.sha(Path(__file__)))
    c.atomic_json(OUT/'stage_F_audit.json',result)
    print(c.encode({k:v for k,v in result.items() if k not in ('primary_replication','tests','figure_QC','assumptions')}).decode())


def freeze():
    files=[p for p in f.OUT.rglob('*') if p.is_file() and p.name!='MANIFEST_SHA256_stage_F.json' and not p.name.endswith('.tmp')]
    files.extend(f.ROOT/'scripts/pra_counterrotating_multipoles'/name for name in ['ablation_replication_common.py','run_ablation_replication.py','run_ablation_controls.py','ablation_statistics.py','analyze_ablation_replication.py','finalize_ablation_replication.py','RUN_ABLATION_REPLICATION.md'])
    files.append(f.ROOT/'tests/test_ablation_replication.py')
    def entry(p):return p.relative_to(f.ROOT).as_posix(),dict(sha256=c.sha(p),bytes=p.stat().st_size)
    with ThreadPoolExecutor(max_workers=8) as pool:value=dict(pool.map(entry,sorted(set(files)),buffersize=32))
    c.atomic_json(f.OUT/'MANIFEST_SHA256_stage_F.json',value);print(f'Frozen F files: {len(value)}')


def verify():
    value=c.read_json(f.OUT/'MANIFEST_SHA256_stage_F.json')
    def check(item):
        name,record=item;path=(f.ROOT/name).resolve()
        if not path.is_relative_to(f.ROOT.resolve()) or c.sha(path)!=record['sha256']:raise RuntimeError(f'F artifact changed: {name}')
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(check,value.items(),buffersize=32):pass
    print(c.encode(dict(status='PASS',manifest_files=len(value))).decode())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--qualify',action='store_true');p.add_argument('--figures',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--freeze',action='store_true');p.add_argument('--verify',action='store_true');args=p.parse_args()
    if args.qualify:qualify()
    if args.figures:figures()
    if args.audit:audit()
    if args.freeze:freeze()
    if args.verify:verify()
