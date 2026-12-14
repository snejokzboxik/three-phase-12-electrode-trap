"""Independent central averaged flow and phase-resolved M3 for stage D."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import math
from pathlib import Path
import subprocess
import time
import numpy as np
import run_synthetic as d
c=d.c
OUT=d.OUT / "average"
SOURCE=d.ROOT / "src/three_phase_trap/native/synthetic_average.cpp"
BUILD=OUT / "build"
_lib=None


class Result(ctypes.Structure):
    _fields_=[("centre_status",ctypes.c_int),("m3_status",ctypes.c_int),
              ("steps",ctypes.c_longlong),("nfev",ctypes.c_longlong),("event_nodes",ctypes.c_longlong),
              *[(k,ctypes.c_double) for k in ("centre_exit_rf","m3_exit_rf","reached_rf","max_energy_error","max_j_error","max_map_bound")],
              ("final_state",ctypes.c_double*4)]


def build():
    header=d.ROOT / "outputs/article_control_study/v6/build/dop853_table.h"
    spec=dict(source_sha256=c.sha(SOURCE),header_sha256=c.sha(header),fast_math=False,fp_contraction=False)
    if (BUILD / "build.json").exists():
        saved=c.read_json(BUILD / "build.json")
        if any(saved[k]!=v for k,v in spec.items()) or c.sha(BUILD / "synthetic_average.dll")!=saved["dll_sha256"]:
            raise RuntimeError("Frozen average build changed")
        return saved
    BUILD.mkdir(parents=True,exist_ok=True)
    compiler="C:/msys64/ucrt64/bin/g++.exe"
    command=[compiler,"-std=c++17","-O3","-ffp-contract=off","-shared","-static","-static-libgcc","-static-libstdc++",
             "-I",str(header.parent.relative_to(d.ROOT)),str(SOURCE.relative_to(d.ROOT)),
             "-o",str((BUILD / "synthetic_average.dll").relative_to(d.ROOT))]
    subprocess.run(command,check=True,cwd=d.ROOT)
    spec.update(dll_sha256=c.sha(BUILD / "synthetic_average.dll"),command=command,
                compiler=subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],
                tableau_origin="SciPy DOP853 numerical coefficients, BSD-3-Clause; frozen RF build header")
    c.atomic_json(BUILD / "build.json",spec)
    return spec


def library():
    global _lib
    if _lib is None:
        lib=ctypes.CDLL(str(BUILD / "synthetic_average.dll"))
        ptr=ctypes.POINTER(ctypes.c_double)
        lib.average_integrate.argtypes=[ctypes.c_int,ctypes.c_int,*([ctypes.c_double]*3),ptr,
                                       *([ctypes.c_double]*4),ctypes.POINTER(Result)]
        lib.average_integrate.restype=ctypes.c_int
        lib.average_rhs.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ptr,ptr]
        lib.reconstructed_radius.argtypes=[ctypes.c_int,ctypes.c_int,*([ctypes.c_double]*3),ptr,ctypes.c_double]
        lib.reconstructed_radius.restype=ctypes.c_double
        _lib=lib
    return _lib


def integrate(mode,initial,horizon=1000.,max_step=.25,rtol=2e-11,atol=2e-13):
    state=np.ascontiguousarray(initial,dtype=float)
    if state.shape!=(4,) or not np.all(np.isfinite(state)):
        raise ValueError("Finite slow state (X,u) required")
    result=Result(); m=mode
    library().average_integrate(m['p'],m['n'] or m['p']+1,m['beta'],m['g'],m['phase_rad'],
        state.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),horizon,rtol,atol,max_step,ctypes.byref(result))
    statuses={0:"retained",1:"escaped",2:"numerical_error",3:"initial_exit"}
    return dict(centre_status=statuses[result.centre_status],m3_status=statuses[result.m3_status],
        centre_exit_RF=result.centre_exit_rf if result.centre_exit_rf>=0 else None,
        m3_exit_RF=result.m3_exit_rf if result.m3_exit_rf>=0 else None,
        reached_RF=result.reached_rf,final_slow_state=list(result.final_state),
        steps=result.steps,nfev=result.nfev,event_nodes=result.event_nodes,
        max_energy_error_Estar=result.max_energy_error,max_j_error=result.max_j_error,
        max_map_deformation_bound=result.max_map_bound)


def config(case):
    i=case['identity'];f=i['field'];par=i['params']
    return dict(mode=dict(p=f['p'],n=f['n'],beta=f['beta'],g=par['g'],eta=par['eta'],phase_rad=i['phase_rad']),
                replicate=case['replicate'],launch_protocol=i['launch_protocol'],seed=i['seed'],
                horizon_RF=1000.,max_slow_step=.25,rtol=2e-11,atol=2e-13)


def key(case):
    return c.digest(config(case))


def job(case,cfg,start,profile="primary"):
    identifier=int(start['id']); folder=OUT / profile / key(case)
    path=folder / f"outcomes/{identifier:04d}.json"
    cfgsha=c.digest(cfg)
    if path.exists():
        saved=c.read_json(path)
        if saved['config_sha256']!=cfgsha:
            raise RuntimeError("Average configuration changed")
        return saved
    if any(start[k]=='' for k in ('centre_x','centre_y','centre_vx_tau','centre_vy_tau')):
        result=dict(centre_status="launch_unresolved",m3_status="launch_unresolved",centre_exit_RF=None,m3_exit_RF=None)
    else:
        initial=[float(start[k]) for k in ('centre_x','centre_y','centre_vx_tau','centre_vy_tau')]
        initial[2]/=cfg['mode']['g'];initial[3]/=cfg['mode']['g']
        result=integrate(cfg['mode'],initial,horizon=cfg['horizon_RF'],max_step=cfg['max_slow_step'],rtol=cfg['rtol'],atol=cfg['atol'])
    result.update(id=identifier,replicate=case['replicate'],config_sha256=cfgsha)
    c.atomic_json(path,result)
    return result


def active_cases():
    registry=d.load();groups={'synthetic_main','strong_g2','fixed_lab_control','phase_pilot'}
    for group in ('phase_extension','strong_g4_conditional'):
        path=d.OUT / f"decisions/{group}.json"
        if path.exists() and c.read_json(path)['run']:
            groups.add(group)
    return [case for case in registry['cases'] if groups.intersection(case['groups'])]


def run(workers=4):
    build_info=build();library()
    frozen=dict(source_sha256=c.sha(SOURCE),wrapper_sha256=c.sha(Path(__file__)),build=build_info,
                model="dX/dsigma=u; du/dsigma=-[(p-1)r^(2p-4)+(n-1)beta^2*r^(2n-4)]X",
                reconstruction="X+g*grad f(X,sigma/g+phase); prescribed polynomial valid globally",
                event="dense centre Bernstein convex hull, Lipschitz and radial-derivative bounds, fast phase retained; unresolved explicit",
                map_scope="formal forward leading reconstruction; invertibility beyond initial launch is not assumed; deformation bounds saved")
    d.frozen(OUT / "protocol.json",c.encode(frozen))
    jobs=[]
    for case in active_cases():
        cfg=config(case);_,_,starts=d.case_data(case)
        d.frozen(OUT / "primary" / key(case) / "config.json",c.encode(cfg))
        for start in starts:
            if not (OUT / "primary" / key(case) / f"outcomes/{int(start['id']):04d}.json").exists():
                jobs.append((case,cfg,start))
    began=time.perf_counter();cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(job,*args) for args in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%512==0 or count==len(jobs):
                progress=dict(finished_new=count,scheduled=len(jobs),elapsed_seconds=time.perf_counter()-began,workers=workers)
                c.atomic_json(OUT / "progress.json",progress)
                print(c.encode(progress).decode(),flush=True)
    receipt=dict(new_jobs=len(jobs),wall_seconds=time.perf_counter()-began,CPU_seconds=time.process_time()-cpu,workers=workers)
    number=len(list(OUT.glob('execution_*.json')))+1
    c.atomic_json(OUT / f"execution_{number:03d}.json",receipt)
    print(c.encode(receipt).decode())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--build',action='store_true');parser.add_argument('--run',action='store_true')
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if args.build: print(c.encode(build()).decode())
    if args.run: run(args.workers)
