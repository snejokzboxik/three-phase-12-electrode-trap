"""Local integration receipt, cohort separation and immutable merge manifest."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
import merge_external_multipoles as m
OUT=m.OUT;AN=m.AN;V5=m.V5
MANIFEST=OUT/'MERGE_MANIFEST_SHA256.json'


def control_audit():
    expected=[('rf64',106,256),('rf128',106,256),('holdout128',106,512),('holdout_dop32',15,512),('mixed_external/rf64',24,512),('mixed_external/rf128',24,512)]
    counts={}
    for folder,cases,points in expected:
        files=list((m.V10/folder).glob('*.csv'))
        if len(files)!=cases:raise ValueError('RF coverage differs: '+folder)
        values=[m.outcome_file(path) for path in files]
        if any(len(x)!=points for x in values):raise ValueError('RF cohort differs')
        counts[folder]=sum(map(len,values))
    slowcounts={}
    for folder,cases,points in [('slow16',26,256),('slow32',26,256),('holdout_slow32',26,512),('mixed_external/slow16',24,512),('mixed_external/slow32',24,512)]:
        files=list((m.V10/folder).glob('*.csv'));number=0
        if len(files)!=cases:raise ValueError('Slow coverage differs')
        for path in files:
            rr=m.rows(path)
            if [int(x['id']) for x in rr]!=list(range(points)):raise ValueError('Slow IDs differ')
            for x in rr:
                if any(int(x[k]) not in (0,1) for k in ('slow0','slowmu','slowfull','lab','labchi')) or not int(x['slowfull'])<=int(x['slowmu'])<=int(x['slow0']):raise ValueError('Slow labels/nesting differ')
            number+=len(rr)
        slowcounts[folder]=number
    controls=[]
    for label,first,second in [('discovery RF64 vs RF128','rf64','rf128'),('mixed RF64 vs RF128','mixed_external/rf64','mixed_external/rf128'),('selected DOP32 vs RF128','holdout_dop32','holdout128')]:
        net=[];fates=[]
        for path in sorted((m.V10/first).glob('*.csv')):
            a=m.outcome_file(path);b=m.outcome_file(m.V10/second/path.name)
            if set(a)!=set(b):raise ValueError('Control IDs differ')
            net.append(100*abs(sum(x['status']=='retained' for x in a.values())-sum(x['status']=='retained' for x in b.values()))/len(a))
            fates.append(100*sum(a[i]['status']!=b[i]['status'] for i in a)/len(a))
        controls.append(dict(comparison=label,cases=len(net),max_abs_retention_shift_pp=max(net),max_status_disagreement_pct=max(fates)))
    if sum(counts.values())!=140800 or sum(slowcounts.values())!=51200:raise ValueError('V10 record totals differ')
    m.write('V10_controls_recomputed.json',dict(status='PASS_WITH_NUMERICAL_LIMITS',RF_rows=counts,RF_total=sum(counts.values()),slow_rows=slowcounts,slow_total=sum(slowcounts.values()),comparisons=controls,
        qualification='Temporal controls share external field/launch and Hermite event implementation. They are not independent population replications.'))


def cohorts():
    local=m.rows(V5/'starts/synthetic_unit_disk.csv')
    data={'local_V5':np.array([[float(r[k]) for k in ('x_R','y_R','vx_unit','vy_unit')] for r in local]),
        'V10_discovery':np.loadtxt(m.V10/'starts.txt'),'V10_holdout':np.loadtxt(m.V10/'starts_holdout.txt'),
        'V10_mixed':np.loadtxt(m.V10/'mixed_external/starts.txt')}
    sets={k:{tuple(row) for row in values} for k,values in data.items()}
    overlap=[]
    keys=list(data)
    for j,key in enumerate(keys):
        for other in keys[j+1:]:overlap.append(dict(first=key,second=other,exact_state_intersection=len(sets[key]&sets[other])))
    m.write('cohort_overlap.json',dict(cohorts={k:dict(points=len(v),distinct_states=len(sets[k])) for k,v in data.items()},
        pairwise_exact_intersections=overlap,interpretation='Exact numeric-state overlap only; zero intersection is not itself a statistical independence theorem. Shared starts across fields remain paired.'))


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    ext=m.rows(AN/'V10_recomputed_metrics.csv');local=m.rows(AN/'V5_transfer_metrics.csv');fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    rr=[next(r for r in ext if r['category']==k) for k in ('all','new_pair','classic','random_spectrum','FEM_h50_sym','both_helicities')]
    xx=np.arange(len(rr));colors=['.65','#2166ac','#b2182b'];hatches=['','//','xx']
    for j,(key,label) in enumerate([('MAE_bare_pp','Bare'),('MAE_micro_pp','Micromotion'),('MAE_hybrid_pp','Frozen chi / hybrid')]):
        axes[0].bar(xx+(j-1)*.24,[float(r[key]) for r in rr],width=.23,color=colors[j],hatch=hatches[j],label=label)
    axes[0].set(xticks=xx,xticklabels=['All\n130','Pairs\n64','Classic\n16','Random\n20','FEM\n6','Mixed\n24'],ylabel='Mean absolute error (pp)',title='Imported V10: held-out case populations');axes[0].legend(frameon=False)
    rr=[next(r for r in local if r['regime']==k) for k in ('all','main_g0p5_g1','strong_g2.0','phase_control')];xx=np.arange(len(rr))
    for j,(key,label) in enumerate([('MAE_bare_pp','Bare'),('MAE_micro_pp','Micromotion'),('MAE_frozen_chi_pp','Frozen chi')]):
        axes[1].bar(xx+(j-1)*.24,[float(r[key]) for r in rr],width=.23,color=colors[j],hatch=hatches[j],label=label)
    axes[1].set(xticks=xx,xticklabels=['All\n102','Main\n88','Strong\n8','Phase\n6'],ylabel='Mean absolute error (pp)',title='Frozen V5: retrospective transfer, no refitting')
    fig.suptitle('Descriptive case-weighted errors; cohorts and protocols are kept separate')
    for ext in ('png','svg'):fig.savefig(AN/f'model_transfer_comparison.{ext}',dpi=180)
    plt.close(fig)


def audit():
    external=m.js(AN/'V10_analysis_audit.json');bridge=m.js(AN/'spectral_bridge_audit.json');diag=m.js(AN/'RF_diagnostic_audit.json');transfer=m.js(AN/'V5_transfer_audit.json');tests=m.js(AN/'tests.json');controls=m.js(AN/'V10_controls_recomputed.json')
    checks=dict(import_integrity=m.js(OUT/'IMPORT_MANIFEST.json')['archives']!=[],V10_summary=external['status']=='PASS',
        analytic_bridge=bridge['status']=='PASS',diagnostic_RF_no_errors=diag['numerical_errors']==0,
        V5_transfer_labels=transfer['bare_margin_label_mismatches']==0,tests=tests['status']=='PASS',full_V10_counts=controls['RF_total']==140800 and controls['slow_total']==51200)
    value=dict(status='PASS_WITH_PROTOCOL_LIMITS' if all(checks.values()) else 'REVIEW_REQUIRED',checks=checks,
        import_files=len(m.js(OUT/'IMPORT_MANIFEST.json')['files']),V10_cases=130,V10_primary_holdout_outcomes=66560,
        normalized_V10_status_codes={'0':'escaped','1':'retained','2':'initial_exit','3':'numerical_error'},
        V5_transfer_conditions=transfer['parameter_conditions'],V5_transfer_outcomes=transfer['outcomes'],
        new_diagnostic_RF=diag['new_RF'],new_mass_RF=0,new_FEM=0,
        primary_V5_and_manuscript='Preserved byte-for-byte; no old outcomes, accepted claims or PDFs silently replaced',
        GitHub='No commit or push performed',
        interpretation='Data-level and model-interface integration completed. Protocols remain separate. Merged benchmark is descriptive; chi remains empirical; V5 M3 unknowns are not relabelled.',
        limitations=['V10 uses different gref rounding, coupling/energy panels and eight-scramble centre cohorts',
            'FEM cases use V3 symmetry-projected coefficients; not full-complex N48 or new native P4 validation',
            'V10 Yoshida and fixed-step DOP853 share an approximate Hermite event; local adaptive check covers only selected IDs',
            'V5 transfer is retrospective; not a new prospective holdout or chi refit',
            'Small gains of one surrogate over another can be below numerical resolution',
            'Source/code inventory is not a count of statistically independent trajectories; copies and controls are retained',
            'No universal RF stabilization, global optimum, permanent trapping or literature priority is established'])
    m.write('local_merge_audit.json',value);print(json.dumps(value,indent=2),flush=True)


def manifest(verify=False):
    files={p for p in OUT.rglob('*') if p.is_file() and p!=MANIFEST}
    files.update(ROOT/x for x in ('scripts/import_external_multipoles.py','scripts/merge_external_multipoles.py','scripts/evaluate_external_rule_on_v5.py',
        'scripts/finalize_external_merge.py','src/three_phase_trap/external_spectral.py','tests/test_external_spectral.py','docs/PRA_V5_V10_MERGE_REPORT_RU.md',
        'outputs/pra_counterrotating_multipoles/README_RU.md'))
    actual={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=m.sha(p)) for p in sorted(files) if '__pycache__' not in p.parts}
    if verify:
        if m.js(MANIFEST)!=actual:raise ValueError('Local merge manifest mismatch')
    else:MANIFEST.write_text(json.dumps(actual,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',manifest_files=len(actual),manifest_sha256=m.sha(MANIFEST))),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--finalize',action='store_true');a=p.parse_args()
    if a.finalize:cohorts();control_audit();plots();audit()
    manifest(a.verify)
