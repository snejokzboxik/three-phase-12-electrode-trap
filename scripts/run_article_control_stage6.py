"""Frozen matched V12 cohort, ablations, sensitivities and fixed long panel.

Historical checkpoints are read only. New compiled outcomes have separate
identities, provenance and build hashes. Errors never enter retention counts.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,json,hashlib,time,csv,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import run_acceptance_v12 as old
from three_phase_trap.compiled_acceptance import compiled_segment
from three_phase_trap.long_rf_run import write_json,run_lock
OUT=ROOT/'outputs/article_control_study/v6'
ARCHIVE=ROOT/'outputs/octupole_comparison_home/dimensionless_acceptance_v12'
MATCH=ARCHIVE/'runs/553b80612e379086a46e_matched_ref4mm_phase0_4x256'
EQUAL=ARCHIVE/'runs/e6bf3a33795e4a5354a8_equal_broad_lambda_h50_4x256'

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def freeze(path,value):
    if path.exists():
        if read(path)!=value:raise ValueError(f'Frozen inputs changed: {path}')
    else:write_json(path,value)

def plan():
    build=read(OUT/'build/build.json')
    for path,key in [(ROOT/'src/three_phase_trap/native/dop853_n48.cpp','source_sha256'),
                     (OUT/'build/dop853_table.h','header_sha256'),(OUT/'build/dop853_n48.dll','dll_sha256')]:
        assert old._sha(path)==build[key],f'build mismatch: {path}'
    validation=read(OUT/'backend_validation.json')
    assert validation['passed'] and validation['build_sha256']==old._sha(OUT/'build/build.json')
    samples={};tables={}
    for rep in range(8):
        states,table=old._generate_samples(rep,8,121112,0,.0075,5)
        tables[rep]=table
        for i,y in enumerate(states):samples[f'r{rep:02d}_{i:06d}']=y.tolist()
    for rep in range(4):
        assert old._sha(MATCH/f'initial_states_r{rep:02d}.csv')==old._sha(EQUAL/f'initial_states_r{rep:02d}.csv')
        with (MATCH/f'initial_states_r{rep:02d}.csv').open() as stream:rows=list(csv.DictReader(stream))
        for i,row in enumerate(rows):
            expected=[float(row[k])/scale for k,scale in [('x0_m',old.LENGTH),('y0_m',old.LENGTH),
                       ('vx0_m_s',old.LENGTH*old.OMEGA),('vy0_m_s',old.LENGTH*old.OMEGA)]]
            np.testing.assert_allclose(samples[f'r{rep:02d}_{i:06d}'],expected,rtol=2e-15,atol=2e-17)
    specs={};cases=[]
    def panel(name,kinds,reps,count,*,mesh=50,reference=4,phase=0,step=1/64):
        group,_=old._make_model_specs(kinds,[mesh],[1.0],'matched',reference,phase)
        for spec in group:
            key=digest(spec);specs[key]=spec
            for rep in range(reps):
                for i in range(count):
                    sid=f'r{rep:02d}_{i:06d}'
                    cases.append(dict(panel=name,kind=spec['kind'],model=spec['name'],spec_key=key,
                                      sample_id=sid,state=samples[sid],horizon=1000,step=step))
    panel('primary',['A','B','C'],8,256)
    panel('ideal',['idealA','idealB','idealC'],4,256)
    for ref in (2,6):panel(f'reference{ref}mm',['A','B','C'],4,64,reference=ref)
    for phase in (90,180,270):panel(f'phase{phase}',['A','B','C'],4,64,phase=phase)
    panel('mesh35',['A','B','C'],4,32,mesh=35)
    panel('step128',['A','B','C'],4,32,step=1/128)
    selected=(ARCHIVE/'validation/long_time_selection_v12.txt').read_text().splitlines()
    selected=sorted(set(selected));assert len(selected)==64
    rng=np.random.default_rng(121216)
    for rep in range(4,8):
        selected.extend(f'r{rep:02d}_{i:06d}' for i in sorted(rng.choice(256,16,replace=False)))
    assert len(selected)==128 and all(sid in samples for sid in selected)
    primary=[c for c in cases if c['panel']=='primary']
    for case in primary:
        if case['sample_id'] in selected:cases.append(dict(case,panel='long3000',horizon=3000))
    for case in cases:
        case['case_id']=f"{case['panel']}_{case['kind']}_{case['sample_id']}"
        # Execution identity ignores diagnostic metadata that does not affect ODE.
        spec=specs[case['spec_key']]
        physical={k:spec[k] for k in ('cosine','sine','coupling','phase_deg','length_m','reference_radius_m','aperture_rho')}
        case['physics_hash']=digest(dict(field=physical,state=case['state'],step=case['step'],horizon=case['horizon'],segment=250,
                                        rtol=2e-10,atol=2e-12,build_sha256=old._sha(OUT/'build/build.json')))
    protocol=dict(study='Matched finite-time V12 R/S/D; stage 6',seed=121112,primary_replicates=8,primary_power=8,
                  precision_target='95% paired replica Student-t CI half width <=0.05 for A-B and A-C; fixed size, no optional stopping',
                  samples=samples,specs=specs,cases=cases,long_selection=sorted(selected),
                  long_selection_note='first 64 from archived outcome-blind list; extra four scrambles selected with seed121216 before new outcomes',
                  archive_config_sha256={str(p.relative_to(ROOT)):old._sha(p) for p in (MATCH/'config.json',EQUAL/'config.json')},
                  build=build,validation_sha256=old._sha(OUT/'backend_validation.json'),
                  wrapper_sha256=old._sha(ROOT/'src/three_phase_trap/compiled_acceptance.py'),
                  runner_sha256=old._sha(Path(__file__)),event='full dense degree14 radial Bernstein audit; unresolved grazing is an error',
                  phase_scope='fixed phases 0,90,180,270; no uniform phase average',
                  native_panel='fixed sample r00_000000 and r00_000001, ABC, h35/h50, 1000RF; separate P4 controls',
                  scipy_panel='r01_000000..000003, ABC, 1000RF; independent current SciPy controls')
    freeze(OUT/'protocol.json',protocol)
    return protocol

def archive_rows(protocol):
    current={s['kind']:s for s in protocol['specs'].values() if s['mesh_um']==50 and s['phase_deg']==0 and s['comparison_radius_m']==.004 and not s['kind'].startswith('ideal')}
    records={}
    for directory,kinds in [(EQUAL,{'A'}),(MATCH,{'B','C'})]:
        archived={s['kind']:s for s in read(directory/'model_coefficients.json') if s['mesh_um']==50 and s['scale_factor']==1}
        for kind in kinds:
            for key in ('cosine','sine','coupling','voltage_V','reference_radius_m','length_m','aperture_rho','phase_deg','source_sha256'):
                assert archived[kind][key]==current[kind][key],(kind,key)
        config=read(directory/'config.json')
        assert config['seed']==121112 and config['horizon_RF']==1000 and config['segment_RF']==250
        assert config['solver']['max_step_rf_fraction']==1/64
        for path in (directory/'checkpoints').rglob('*.json'):
            row=read(path)
            if row.get('kind') not in kinds or row.get('mesh_um')!=50 or row.get('scale_factor')!=1:continue
            assert row['complete'] and row['status'] in ('retained','escaped') and row['horizon_RF']==1000
            records[(row['kind'],row['sample_id'])]=dict(row,origin='archive_scipy',origin_path=str(path.relative_to(ROOT)),origin_sha256=old._sha(path))
    assert sum(k[0]=='A' for k in records)==1024
    return records

def worker(item):
    case,spec,previous=item
    old._init_worker([spec],{});model=old._WORKER_MODELS[spec['name']][0]
    path=OUT/'checkpoints'/f"{case['case_id']}.json"
    y=np.array(case['state']);start=0.;nfev=0;steps=0;hidden=False;maximum=float(np.linalg.norm(y[:2]));began=time.perf_counter()
    if previous:
        if previous['status']=='escaped':
            row=dict(previous,case_id=case['case_id'],panel=case['panel'],physics_hash=case['physics_hash'],horizon_RF=case['horizon'],origin='absorbing_prior_exit')
            write_json(path,row);return row
        y=np.array(previous['state_dimensionless']);start=1000.;nfev=previous['nfev'];maximum=previous['max_radius_sampled_rho']
    for end in range(int(start)+250,case['horizon']+1,250):
        result,diag=compiled_segment(model,y,start,end,max_step_rf=case['step'])
        y=result.final_state;start=result.reached_period;nfev+=result.nfev;steps+=diag['steps'];hidden|=diag['hidden_exit']
        maximum=max(maximum,result.max_radius_sampled_rho)
        row=dict(case_id=case['case_id'],panel=case['panel'],kind=case['kind'],model=case['model'],sample_id=case['sample_id'],
                 physics_hash=case['physics_hash'],status=result.status,complete=result.status=='escaped' or (result.status=='retained' and end==case['horizon']),
                 horizon_RF=case['horizon'],reached_RF=start,escape_RF=result.escape_period,state_dimensionless=y.tolist(),
                 max_radius_sampled_rho=maximum,nfev=nfev,steps=steps,hidden_exit=hidden,voltage_V=spec['voltage_V'],
                 origin='compiled_dop853',wall_s=time.perf_counter()-began,message=result.message)
        write_json(path,row)
        if result.status!='retained':break
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--plan-only',action='store_true');args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'checkpoints').mkdir(exist_ok=True)
    with run_lock(OUT):
        protocol=plan();print(f"Frozen {len(protocol['cases'])} panel outcomes",flush=True)
        if args.plan_only:return
        archived=archive_rows(protocol);rows={};physical={}
        # Primary first; identical R/S trajectories at other reference radii reuse it.
        panels=list(dict.fromkeys(c['panel'] for c in protocol['cases']))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for panel in panels:
                futures={};aliases=[]
                for case in (c for c in protocol['cases'] if c['panel']==panel):
                    path=OUT/'checkpoints'/f"{case['case_id']}.json";spec=protocol['specs'][case['spec_key']]
                    row=read(path) if path.exists() else None
                    if row and row['physics_hash']!=case['physics_hash']:raise ValueError('Checkpoint physics changed')
                    if row and row['complete']:
                        rows[case['case_id']]=row;physical[case['physics_hash']]=row;continue
                    old_row=archived.get((case['kind'],case['sample_id'])) if panel=='primary' else None
                    equivalent=old_row or physical.get(case['physics_hash'])
                    if equivalent:
                        row=dict(equivalent,case_id=case['case_id'],panel=panel,physics_hash=case['physics_hash'])
                        if not old_row:row.update(origin='identical_physics_reuse',reused_case_id=equivalent['case_id'])
                        write_json(path,row);rows[case['case_id']]=row;physical[case['physics_hash']]=row;continue
                    previous=rows.get(f"primary_{case['kind']}_{case['sample_id']}") if panel=='long3000' else None
                    futures[pool.submit(worker,(case,spec,previous))]=case
                done=0
                for future in as_completed(futures):
                    row=future.result();case=futures[future];rows[case['case_id']]=row;physical[case['physics_hash']]=row;done+=1
                    if done%256==0:print(f'{panel}: {done}/{len(futures)} new trajectories',flush=True)
                subset=[r for r in rows.values() if r['panel']==panel]
                report=dict(panel=panel,planned=sum(c['panel']==panel for c in protocol['cases']),records=len(subset),
                            complete=sum(r['complete'] for r in subset),numerical_errors=sum(r['status']=='numerical_error' for r in subset))
                write_json(OUT/f'progress_{panel}.json',report);print(json.dumps(report),flush=True)
        assert len(rows)==len(protocol['cases'])
        failures=[r['case_id'] for r in rows.values() if not r['complete']]
        write_json(OUT/'completion.json',dict(planned=len(rows),complete=len(rows)-len(failures),unresolved=failures,
                   protocol_sha256=old._sha(OUT/'protocol.json'),checkpoints_sha256={r['case_id']:old._sha(OUT/'checkpoints'/f"{r['case_id']}.json") for r in rows.values()}))
        if failures:raise RuntimeError(f'{len(failures)} unresolved outcomes; no ensemble claim')

if __name__=='__main__':main()
