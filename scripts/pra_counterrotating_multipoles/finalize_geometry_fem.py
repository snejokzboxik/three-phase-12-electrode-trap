"""Stage E scientific figures, claim limits, final audit and integrity manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import platform
from importlib.metadata import version
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import build_geometry_fem as e
import analyze_geometry_rf as rf
c=e.c
OUT=e.OUT/'analysis'


def figures():
    out=e.OUT/'figures';out.mkdir(parents=True,exist_ok=True)
    coeff=c.read_csv(e.OUT/'field_analysis/coefficients.csv');barriers=c.read_csv(e.OUT/'field_analysis/barrier_controls.csv')
    archive=c.read_csv(e.OUT/'archive_comparison/MFS_FEM.csv');old=c.read_csv(e.ROOT/'outputs/geometry_mechanism/geometry_mechanism_v2/geometry_summary.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout='constrained')
    old=sorted(old,key=lambda x:float(x['rod_mm']))
    axes[0].plot([float(r['rod_mm']) for r in old],[2*float(r['ratio']) for r in old],color='.65',ls='--',label='MFS, 17 radii')
    for h,marker in [(50,'o'),(35,'x')]:
        rows=sorted([r for r in coeff if int(r['mesh_um'])==h],key=lambda x:float(x['rod_radius_mm']))
        axes[0].plot([float(r['rod_radius_mm']) for r in rows],[float(r['beta_abs']) for r in rows],marker,ms=7,label=f'P4 FEM h{h}, four radii')
    axes[0].set(xlabel='Rod radius (mm)',ylabel=r'$\beta=2|c_8/c_4|$',title='Independent geometric trend')
    for scheme,color in [('R','#2474a6'),('S','#db7b2b')]:
        rows=sorted([r for r in barriers if r['scheme']==scheme],key=lambda x:float(x['rod_radius_mm']))
        axes[1].plot([float(r['rod_radius_mm']) for r in rows],[float(r['minimax_h35_eV']) for r in rows],'o',color=color,label=f'{scheme}: FEM h35 full N48')
        other=sorted([r for r in archive if r['scheme']==scheme],key=lambda x:float(x['rod_radius_mm']))
        axes[1].plot([float(r['rod_radius_mm']) for r in other],[float(r['MFS_same_polar_minimax_eV']) for r in other],'x',color=color,label=f'{scheme}: MFS, same minimax grid')
    axes[1].set(xlabel='Rod radius (mm)',ylabel='Minimax barrier (eV)',title='Full sublevel connectivity; matched leading')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8,frameon=False)
    fig.savefig(out/'fields_and_barriers.png',dpi=180);fig.savefig(out/'fields_and_barriers.svg');plt.close(fig)
    counts=c.read_csv(OUT/'RF_replicates.csv');pairs=c.read_csv(OUT/'paired_R_minus_S.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),layout='constrained')
    for scheme,color in [('R','#2474a6'),('S','#db7b2b')]:
        axes[0].plot([float(x['rod_mm']) for x in old],[100*float(x[f'rf_survival_{scheme}']) for x in old],'--',color=color,alpha=.5,label=f'{scheme}: archival MFS/projected Yoshida')
        xs=[];ys=[];low=[];high=[]
        for rod in (.3,.6,1.5,1.9):
            rows=[r for r in counts if float(r['rod_radius_mm'])==rod and int(r['mesh_um'])==35 and r['scheme']==scheme]
            mean,lo,hi=rf.interval([100*int(r['retained'])/256 for r in rows]);xs.append(rod);ys.append(mean);low.append(mean-lo);high.append(hi-mean)
        axes[0].errorbar(xs,ys,yerr=[low,high],fmt='o',color=color,capsize=3,label=f'{scheme}: full-complex FEM h35, 95% CI')
    rows=sorted([r for r in pairs if int(r['mesh_um'])==35],key=lambda x:float(x['rod_radius_mm']))
    x=[float(r['rod_radius_mm']) for r in rows];y=np.array([float(r['delta_R_minus_S_pp']) for r in rows])
    axes[1].errorbar(x,y,yerr=[y-np.array([float(r['CI95_low_pp']) for r in rows]),np.array([float(r['CI95_high_pp']) for r in rows])-y],fmt='o',color='#437b44',capsize=3,label='FEM h35; paired four-scramble CI')
    axes[1].plot([float(r['rod_mm']) for r in old],[float(r['gap_pp']) for r in old],'--',color='.6',label='Archival MFS/projected Yoshida')
    axes[0].set(xlabel='Rod radius (mm)',ylabel='RF retention (%)',ylim=(0,100),title='1000 RF periods; 1024 common lab starts')
    axes[1].set(xlabel='Rod radius (mm)',ylabel='R minus S (percentage points)',title='Paired differences; four independent scrambles')
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7.5,frameon=False)
    fig.savefig(out/'RF_geometry.png',dpi=180);fig.savefig(out/'RF_geometry.svg');plt.close(fig)


def audit():
    field=c.read_json(e.OUT/'field_analysis/audit.json');pop=c.read_json(OUT/'RF_audit.json')
    native=c.read_json(e.OUT/'native_analysis/audit.json');refine=c.read_json(e.OUT/'native_refinement/audit.json')
    references=c.read_json(e.OUT/'native_analysis/canonical_reference_audit.json')
    full=c.read_json(e.OUT/'full_P4_control/audit.json');archive=c.read_json(e.OUT/'archive_comparison/audit.json')
    tests=c.read_json(OUT/'tests.json');qc=c.read_json(OUT/'figure_QC.json');parents=c.read_json(OUT/'parent_integrity.json')
    coefficients=c.read_csv(e.OUT/'field_analysis/coefficients.csv');barriers=c.read_csv(e.OUT/'field_analysis/barrier_controls.csv')
    pairs=c.read_csv(OUT/'paired_R_minus_S.csv');replicates=c.read_csv(OUT/'RF_replicates.csv')
    geometry=[]
    for h in (50,35):
        gaps=[]
        for rep in range(4):
            def retained(rod,scheme):return int(next(r for r in replicates if float(r['rod_radius_mm'])==rod and int(r['mesh_um'])==h and r['scheme']==scheme and int(r['replicate'])==rep)['retained'])
            gaps.append(100*((retained(1.9,'R')-retained(1.9,'S'))-(retained(.3,'R')-retained(.3,'S')))/256)
        mean,lo,hi=rf.interval(gaps);geometry.append(dict(mesh_um=h,contrast='R-S gap at r1.9 minus gap at r0.3',delta_pp=mean,CI95_low_pp=lo,CI95_high_pp=hi))
    (OUT/'geometry_gap_contrasts.csv').write_bytes(c.csv_data(geometry))
    beta=[float(next(r for r in coefficients if float(r['rod_radius_mm'])==rod and int(r['mesh_um'])==35)['beta_abs']) for rod in (.3,.6,1.5,1.9)]
    rbar=[float(next(r for r in barriers if float(r['rod_radius_mm'])==rod and r['scheme']=='R')['minimax_h35_eV']) for rod in (.3,.6,1.5,1.9)]
    sbar=[float(next(r for r in barriers if float(r['rod_radius_mm'])==rod and r['scheme']=='S')['minimax_h35_eV']) for rod in (.3,.6,1.5,1.9)]
    checks=dict(full_P4_sector_equivalence=full['status']=='PASS',field_mesh_cutoff_minimax=field['status']=='PASS',
        RF_population_controls=pop['status']=='PASS_WITH_LIMITS',archive_method_comparison=archive['status']=='PASS',
        native_prespecified_complete=native['native_outcomes']==52 and native['unresolved']==0,
        native_fate_refinement_completed=refine['profiles']>=1 and refine['unresolved_numerical_errors']==0,
        four_radius_trend=all(b>a for a,b in zip(beta,beta[1:])) and all(b>a for a,b in zip(rbar,rbar[1:])) and all(b<a for a,b in zip(sbar,sbar[1:])),
        positive_paired_gaps=all(float(r['CI95_low_pp'])>0 for r in pairs),tests=tests['status']=='PASS',figure_QC=qc['status']=='PASS',
        canonical_archived_reference=references['status']=='COMPLETE_WITH_INDIVIDUAL_LIMITS',
        parent_integrity=all(r['verified'] for r in parents.values()))
    native_registry=c.read_json(e.OUT/'native/registry.json')
    result=dict(stage='E',status='PASS_WITH_NATIVE_LIMITS' if all(checks.values()) else 'COMPLETE_WITH_LIMITS_REVIEW_REQUIRED',checks=checks,
        FEM_validated_radii_mm=[.3,.6,1.5,1.9],new_main_P4_solves=6,reused_main_P4_solutions=2,independent_full_P4_control=full,
        field_audit=field,RF_audit=pop,native_SI_reference_audit=native,additional_native_refinement=refine,
        canonical_archive_reference_audit=references,
        new_RF_integrations=pop['new_RF_primary']+pop['new_RF_controls']+native['additional_N48_references']+references['exact_archive_additional_references'],
        reused_RF_integrations=2048,new_native_profiles=48+native['tight_profiles']+refine['profiles'],reused_native_profiles=4,
        selected_native_scheme_IDs=26,distinct_native_archival_indices=len({j['physical']['id'] for j in native_registry['jobs']}),
        native_primary_profile_sensitive_cases=native['tight_status_disagreements'],
        native_unresolved_fates=refine['tightened_status_disagreements'],
        N48_diagnostic_unit_sensitive_profiles=references['unit_roundtrip_sensitive_diagnostic_profiles'],
        geometry_gap_contrasts=geometry,tests=tests,figure_QC=qc,
        interpretation='four-radius FEM field/barrier trend and full-complex N48 RF population validation; native-P4 diagnosis does not certify every long trajectory',
        native_sensitive_case='R2027, r1.5/h50: cap50 retained; cap100 tight escaped at 605.54846 RF; cap200 tighter retained. Fate unresolved; preserve all profiles; no uniquely converged first-exit claim.',
        other_thirteen_radii='MFS only; not reclassified as FEM',
        statistical_scope='pointwise paired Student-t over four independent scramble differences, no familywise or IID Bernoulli claim',
        environment=dict(python=platform.python_version(),packages={name:version(name) for name in ('numpy','scipy','scikit-fem','meshio','gmsh')},
                         field_solver_BLAS_threads=1,RF_workers=4,native_workers=4),
        spatial_scope='P4 solution on affine polygonal geometry; h50/h35 measured separately; full-domain h400 control validates cyclic constraints only',
        unknown_policy='numerical_error distinct from escaped and retained; profile-sensitive native fate reported separately from integration-error counts',
        source_sha256=c.sha(Path(__file__)))
    c.atomic_json(OUT/'stage_E_audit.json',result)
    print(c.encode({k:v for k,v in result.items() if k not in ('field_audit','RF_audit','native_audit','independent_full_P4_control','tests','figure_QC')}).decode())


def freeze():
    files=[p for p in e.OUT.rglob('*') if p.is_file() and p.name!='MANIFEST_SHA256_stage_E.json' and not p.name.endswith('.tmp')]
    names=['build_geometry_fem.py','analyze_geometry_fields.py','check_geometry_full_p4.py','run_geometry_rf.py','run_geometry_controls.py','analyze_geometry_rf.py','run_geometry_native.py','analyze_geometry_native.py','refine_geometry_native_flag.py','audit_geometry_units.py','finalize_geometry_references.py','compare_geometry_archive.py','finalize_geometry_fem.py','RUN_GEOMETRY_FEM.md']
    files.extend(e.ROOT/'scripts/pra_counterrotating_multipoles'/name for name in names)
    files.append(e.ROOT/'tests/test_counterrotating_geometry.py')
    def entry(p):return p.relative_to(e.ROOT).as_posix(),dict(sha256=c.sha(p),bytes=p.stat().st_size)
    with ThreadPoolExecutor(max_workers=8) as pool:value=dict(pool.map(entry,sorted(set(files)),buffersize=32))
    c.atomic_json(e.OUT/'MANIFEST_SHA256_stage_E.json',value);print(f'Frozen E files: {len(value)}')


def verify():
    manifest=c.read_json(e.OUT/'MANIFEST_SHA256_stage_E.json')
    def check(item):
        name,record=item;path=(e.ROOT/name).resolve()
        if not path.is_relative_to(e.ROOT.resolve()) or c.sha(path)!=record['sha256']:raise RuntimeError(f'E artifact changed: {name}')
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(check,manifest.items(),buffersize=32):pass
    print(c.encode(dict(status='PASS',manifest_files=len(manifest))).decode())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--figures',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--freeze',action='store_true');p.add_argument('--verify',action='store_true');args=p.parse_args()
    if args.figures:figures()
    if args.audit:audit()
    if args.freeze:freeze()
    if args.verify:verify()
