"""Stage E prespecified native-P4 IDs, audited element and aperture crossings.

Historical disputed trajectories may be reused only after matching actual SI
states, native fields, solver settings, kernel sources and absolute-clock plan.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_name]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gc
import math
from pathlib import Path
import time
import numpy as np
import build_geometry_fem as e
from analyze_geometry_fields import voltage
from three_phase_trap.direct_fem import DirectFEMRF
from three_phase_trap.gmsh_mesh import load_gmsh_mesh
from three_phase_trap.v11_native_sampling import NativeTrajectory
from three_phase_trap.stability_rf_p4_v2 import EscapeAuditError
c=e.c
OUT=e.OUT/'native'
SOLVER=dict(steps=50,rtol=2e-9,atol=[2e-13,2e-13,2e-11,2e-11])
KERNELS=['v11_native_sampling.py','stability_rf_p4_v2.py','stability_rf_p4.py','direct_fem.py','direct_fem_dynamics.py','audited_rf.py','gmsh_mesh.py']
_runner=None;_key=None


def prepare():
    selected=c.read_csv(e.BASE/'native_diagnostic_ids.csv')
    starts=np.loadtxt(e.ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    protocol=c.read_json(e.BASE/'configs/protocol.json');omega=2*math.pi*protocol['frequency_Hz']
    sources={name:c.sha(e.ROOT/'src/three_phase_trap'/name) for name in KERNELS}
    olddir=e.ROOT/'outputs/long_time_confinement/v1/native_P4_archive_disagreements'
    oldcfg=c.read_json(olddir/'config.json');oldrows=c.read_csv(olddir/'results.csv')
    old_sources_match=all(oldcfg['kernel_sha256'].get(name)==value for name,value in sources.items())
    jobs=[]
    for r in selected:
        identifier=int(r['id']);rod=float(r['rod_radius_mm']);scheme=r['scheme']
        initial=(starts[identifier]*[.008,.008,.008*omega,.008*omega]).tolist()
        for h in (50,35):
            U=voltage(rod)*(math.sqrt(2) if scheme=='S' else 1.)
            physical=dict(rod_radius_mm=rod,mesh_um=h,scheme=scheme,id=identifier,replicate=int(r['replicate']),
                initial_state_SI=initial,voltage_V=U,phase_rad=0.,horizon_RF=1000,segment_RF=25,solver=SOLVER,
                field_sha256=c.sha(e.assets(rod,h)[1]),mesh_sha256=c.sha(e.assets(rod,h)[0]))
            jobid=c.digest(physical);reuse=None
            if r['selection']=='previously_disputed' and old_sources_match and oldcfg['solver']['steps']==50 and oldcfg['solver']['rtol']==SOLVER['rtol'] and oldcfg['solver']['atol']==SOLVER['atol']:
                for case in oldcfg['cases']:
                    state=[case[k] for k in ('x0_m','y0_m','vx0_m_s','vy0_m_s')]
                    if case['model']==('A' if scheme=='R' else 'B') and case['mesh_um']==h and state==initial and case['voltage_V']==U and case['phase_rad']==0 and case['horizon_RF']==1000:
                        for path,expected in oldcfg['input_sha256'].items():
                            if ('sector_solution.npz' in path or path.endswith('trap.msh')) and c.sha(e.ROOT/path)!=expected:raise RuntimeError('Historical native input changed')
                        row=next(x for x in oldrows if x['job_id']==case['job_id'])
                        reuse=dict(path=(olddir/'results.csv').relative_to(e.ROOT).as_posix(),sha256=c.sha(olddir/'results.csv'),old_job_id=case['job_id'],
                                   status=row['status'],escape_RF=float(row['escape_RF']) if row['escape_RF'] else None,reached_RF=float(row['reached_RF']),
                                   final_state_SI=__import__('json').loads(row['final_state_SI']))
            jobs.append(dict(job_id=jobid,physical=physical,selection=r['selection'],reuse=reuse,
                             source_start=r['lab_start_source'],source_outcome=r['outcome_source']))
    registry=dict(jobs=jobs,source_sha256=c.sha(Path(__file__)),kernel_sha256=sources,protocol=protocol,
        selected_IDs=len(selected),native_outcomes=len(jobs),reused=sum(r['reuse'] is not None for r in jobs),
        selection_sha256=c.sha(e.BASE/'native_diagnostic_ids.csv'),interpretation='outcome-enriched diagnosis, not population estimate')
    e.frozen(OUT/'registry.json',registry);print(c.encode({k:v for k,v in registry.items() if k not in ('jobs','kernel_sha256','protocol')}).decode())


def field(physical):
    global _runner,_key
    key=(physical['rod_radius_mm'],physical['mesh_um'],physical['scheme'])
    if key!=_key:
        _runner=None;gc.collect()
        sector=e.verified_sector(*key[:2]);trap=load_gmsh_mesh(e.assets(*key[:2])[0])
        f=DirectFEMRF(sector,trap,amplitude=1.)
        if key[2]=='S':f.gx.imag=0.;f.gy.imag=0.;f.potential_coefficients.imag=0.
        _runner=NativeTrajectory(f,.008);_key=key
    return _runner


def run_job(job,protocol):
    if job['reuse']:return dict(job_id=job['job_id'],**job['reuse'])
    p=job['physical'];folder=OUT/'cases'/job['job_id'];resultpath=folder/'result.json'
    if resultpath.exists():return c.read_json(resultpath)
    runner=field(p);state=np.array(p['initial_state_SI']);total=dict(nfev=0,checked_steps=0,crossings=0,max_zero_time_run=0,wall_seconds=0.)
    for first in range(0,1000,25):
        last=first+25;path=folder/f'rf_{last:04d}.json'
        if path.exists():r=c.read_json(path)
        else:
            began=time.perf_counter()
            try:
                r=runner.segment(state,protocol['charge_C']*p['voltage_V']/protocol['mass_kg'],protocol['frequency_Hz'],0.,first,last,**SOLVER)
                r['status']='escaped' if r['escape_RF'] is not None else 'retained'
            except EscapeAuditError as exc:
                r=dict(exc.diagnostic,status='numerical_error',error=str(exc))
            except (RuntimeError,ValueError,FloatingPointError) as exc:
                r=dict(status='numerical_error',error=f'{type(exc).__name__}: {exc}',reached_RF=first,escape_RF=None,final_state_SI=state.tolist())
            r.update(segment_RF=[first,last],initial_state_SI=state.tolist(),wall_seconds=time.perf_counter()-began,physical_sha256=c.digest(p))
            c.atomic_json(path,r)
        if r['physical_sha256']!=c.digest(p) or r['initial_state_SI']!=state.tolist() or r['segment_RF']!=[first,last]:raise RuntimeError('Native checkpoint identity differs')
        for name in ('nfev','checked_steps','crossings','wall_seconds'):total[name]+=r.get(name,0)
        total['max_zero_time_run']=max(total['max_zero_time_run'],r.get('max_zero_time_run',0))
        state=np.array(r['final_state_SI'])
        if r['status']!='retained':break
    result=dict(job_id=job['job_id'],status=r['status'],escape_RF=r.get('escape_RF'),reached_RF=r['reached_RF'],
        final_state_SI=r['final_state_SI'],error=r.get('error'),physical_sha256=c.digest(p),**total)
    c.atomic_json(resultpath,result);return result


def run(workers):
    reg=c.read_json(OUT/'registry.json')
    if reg['source_sha256']!=c.sha(Path(__file__)) or any(c.sha(e.ROOT/'src/three_phase_trap'/k)!=v for k,v in reg['kernel_sha256'].items()):raise RuntimeError('Native source changed')
    jobs=sorted([j for j in reg['jobs'] if j['reuse'] is None and not (OUT/'cases'/j['job_id']/'result.json').exists()],
                key=lambda j:(j['physical']['rod_radius_mm'],j['physical']['mesh_um'],j['physical']['scheme'],j['physical']['id']))
    began=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_job,j,reg['protocol']) for j in jobs]
        for count,future in enumerate(as_completed(futures),1):
            row=future.result();progress=dict(finished_new=count,scheduled=len(jobs),job_id=row['job_id'],status=row['status'],wall_seconds=time.perf_counter()-began)
            c.atomic_json(OUT/'progress.json',progress);print(c.encode(progress).decode(),flush=True)
    c.atomic_json(OUT/'execution.json',dict(new_jobs=len(jobs),reused=reg['reused'],wall_seconds=time.perf_counter()-began,workers=workers))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.prepare:prepare()
    if args.run:run(args.workers)
