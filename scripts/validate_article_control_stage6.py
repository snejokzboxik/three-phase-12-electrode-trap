"""Fixed independent SciPy and native-P4 controls for the matched cohort."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,json,time,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import run_article_control_stage6 as study
import run_acceptance_v12 as v12
from three_phase_trap.long_rf_run import write_json
from three_phase_trap.dimensionless_dynamics_v12 import integrate_segment
from three_phase_trap.compiled_acceptance import compiled_segment
OUT=study.OUT
NATIVE_OUT=OUT/'native_controls_corrected'

def scipy_case(item):
    case,spec=item
    v12._init_worker([spec],{});model=v12._WORKER_MODELS[spec['name']][0]
    results={};began=time.perf_counter()
    for backend,integrator in [('scipy',integrate_segment),('compiled',compiled_segment)]:
        y=np.array(case['state']);start=0.
        for end in [250,500,750,1000]:
            result=integrator(model,y,start,end,samples_per_rf=4)
            if backend=='compiled':result=result[0]
            y=result.final_state;start=result.reached_period
            if result.status!='retained':break
        results[backend]=dict(status=result.status,reached_RF=start,state=y.tolist())
    a,b=results.values();error=float(np.max(np.abs(np.array(a['state'])-b['state'])))
    row=dict(case_id=case['case_id'],results=results,state_error=error,clock_error_RF=abs(a['reached_RF']-b['reached_RF']),
             passed=a['status']==b['status'] and error<2e-6 and abs(a['reached_RF']-b['reached_RF'])<2e-5,wall_s=time.perf_counter()-began)
    write_json(OUT/'scipy_controls'/f"{case['case_id']}.json",row);return row

def native_group(item):
    mesh,kind,cases=item
    import run_v11_fem_checks as native
    native.init_worker(mesh,kind)
    q,_=v12._load_q(mesh,kind)
    angles=(np.arange(96)+.317)*2*np.pi/96
    points=.0075*np.column_stack((np.cos(angles),np.sin(angles)))
    _,ec,es=native._runner.field.sample(points);qc,qs=q.field_quadratures(points)
    discrepancy=float(np.linalg.norm(np.column_stack((ec-qc,es-qs)))/np.linalg.norm(np.column_stack((ec,es))))
    if discrepancy>.001:raise ValueError(f'native/N48 field mismatch {mesh}/{kind}: {discrepancy}')
    rows=[]
    for case in cases:
        path=NATIVE_OUT/'checkpoints'/case['job_id']/'result.json'
        if path.exists():row=study.read(path)
        else:
            row=native.run_case(NATIVE_OUT,case,25)
            row['native_N48_ring_relative_rms']=discrepancy
            write_json(path,row)
        rows.append(row);print(f"P4 h{mesh}/{kind}: {case['reason']} {row['status']} {row['reached_RF']:.8f} RF",flush=True)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['scipy','native']);p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    protocol=study.read(OUT/'protocol.json')
    if args.kind=='scipy':
        (OUT/'scipy_controls').mkdir(exist_ok=True)
        cases=[c for c in protocol['cases'] if c['panel']=='primary' and c['sample_id'] in [f'r01_{i:06d}' for i in range(4)]]
        # The SciPy branch was frozen before the unrelated native-loader fix.
        source=OUT/'validation_driver_before_rotation_fix.py'
        study.freeze(OUT/'scipy_controls/config.json',dict(cases=cases,source_sha256=v12._sha(source),
                     reference_kernel_sha256=v12._sha(ROOT/'src/three_phase_trap/dimensionless_dynamics_v12.py'),tolerances='2e-10,2e-12,max_step1/64RF,segments250RF'))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(scipy_case,(c,protocol['specs'][c['spec_key']])) for c in cases if not (OUT/'scipy_controls'/f"{c['case_id']}.json").exists()]
            for f in as_completed(jobs):print(json.dumps(f.result()),flush=True)
        rows=[study.read(OUT/'scipy_controls'/f"{c['case_id']}.json") for c in cases]
        write_json(OUT/'scipy_controls/summary.json',dict(cases=12,passed=all(r['passed'] for r in rows),results=rows))
    else:
        import run_v11_fem_checks as native
        directory=NATIVE_OUT;directory.mkdir(exist_ok=True)
        candidates=[]
        for c in protocol['cases']:
            if c['panel']!='primary' or c['sample_id'] not in ('r00_000000','r00_000001'):continue
            spec=protocol['specs'][c['spec_key']];scales=[v12.LENGTH,v12.LENGTH,v12.LENGTH*v12.OMEGA,v12.LENGTH*v12.OMEGA]
            candidates.append(dict(model=c['kind'],**dict(zip(native.STATE,np.array(c['state'])*scales)),phase_rad=0.,
                                   voltage_V=spec['voltage_V'],reason=c['sample_id']))
        cases=native.case_rows(candidates,1000);assets=native.preflight()
        study.freeze(directory/'config.json',dict(cases=cases,**assets,solver=native.SOLVER,segment_RF=25,
                     source_sha256=v12._sha(Path(__file__)),sampling_kernel_sha256=v12._sha(ROOT/'src/three_phase_trap/v11_native_sampling.py'),
                     loader_sha256=v12._sha(ROOT/'scripts/run_v11_fem_checks.py'),
                     B_projection='gx,gy,and potential_coefficients imaginary parts zero after full tiling'))
        groups=[(m,k,[c for c in cases if c['mesh_um']==m and c['model']==k]) for m in (35,50) for k in ('A','B','C')]
        rows=[]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for f in as_completed([pool.submit(native_group,g) for g in groups]):rows.extend(f.result())
        write_json(directory/'summary.json',dict(cases=12,complete=sum(r['status'] in ('retained','escaped') for r in rows),results=rows))

if __name__=='__main__':main()
