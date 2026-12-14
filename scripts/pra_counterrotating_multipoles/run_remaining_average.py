"""Full 2^3 launch/event diagnostics, with exact deduplication and unknowns."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import ctypes
import hashlib
from pathlib import Path
import subprocess
import time
import numpy as np
import run_remaining_claims as r
from three_phase_trap.counterrotating import lab_to_centre,micromotion
c=r.c;f=r.f;ROOT=r.ROOT;OUT=r.OUT/'average';BUILD=OUT/'build';G=c.read_json(r.BASE/'configs/protocol.json')['g_ref']
SOURCE=ROOT/'src/three_phase_trap/native/remaining_average.cpp'
_lib=None


class Result(ctypes.Structure):
    _fields_=[('centre_status',ctypes.c_int),('m3_status',ctypes.c_int),
        *[(k,ctypes.c_longlong) for k in ('steps','nfev','event_nodes')],
        *[(k,ctypes.c_double) for k in ('centre_exit_rf','m3_exit_rf','reached_rf','max_energy_error','max_j_error','max_map_bound')],('final_state',ctypes.c_double*4)]


def build():
    header=ROOT/'outputs/article_control_study/v6/build/dop853_table.h'
    spec=dict(source_sha256=c.sha(SOURCE),header_sha256=c.sha(header))
    if (BUILD/'build.json').exists():
        old=c.read_json(BUILD/'build.json')
        if any(old[k]!=v for k,v in spec.items()) or old['dll_sha256']!=c.sha(BUILD/'remaining_average.dll'):raise RuntimeError('G build changed')
        return old
    BUILD.mkdir(parents=True,exist_ok=True)
    command=['C:/msys64/ucrt64/bin/g++.exe','-std=c++17','-O3','-ffp-contract=off','-shared','-static','-static-libgcc','-static-libstdc++',
        '-I',str(header.parent.relative_to(ROOT)),str(SOURCE.relative_to(ROOT)),'-o',str((BUILD/'remaining_average.dll').relative_to(ROOT))]
    subprocess.run(command,cwd=ROOT,check=True);spec.update(command=command,dll_sha256=c.sha(BUILD/'remaining_average.dll'))
    f.frozen(BUILD/'build.json',spec);return spec


def library():
    global _lib
    if _lib is None:
        lib=ctypes.CDLL(str(BUILD/'remaining_average.dll'));P=ctypes.POINTER(ctypes.c_double)
        lib.remaining_integrate.argtypes=[ctypes.c_int,P,*([ctypes.c_double]*3),P,*([ctypes.c_double]*4),ctypes.POINTER(Result)]
        lib.remaining_integrate.restype=ctypes.c_int
        lib.remaining_rhs.argtypes=[ctypes.c_int,P,ctypes.c_double,ctypes.c_double,P,P]
        lib.remaining_radius.argtypes=[ctypes.c_int,P,*([ctypes.c_double]*3),P,ctypes.c_double];lib.remaining_radius.restype=ctypes.c_double
        _lib=lib
    return _lib


def integrate(model,initial,horizon=1000.,step=.25,rtol=2e-11,atol=2e-13):
    a=c.packed(model);y=np.ascontiguousarray(initial,dtype=float);P=ctypes.POINTER(ctypes.c_double);out=Result()
    if y.shape!=(4,) or not np.isfinite(y).all():raise ValueError('Finite slow state required')
    library().remaining_integrate(len(model.cosine),a.ctypes.data_as(P),model.coupling,G,model.phase_rad,y.ctypes.data_as(P),horizon,rtol,atol,step,ctypes.byref(out))
    names={0:'retained',1:'escaped',2:'numerical_error',3:'initial_exit',4:'domain_unresolved'}
    return dict(centre_status=names[out.centre_status],m3_status=names[out.m3_status],
        centre_exit_RF=out.centre_exit_rf if out.centre_exit_rf>=0 else None,m3_exit_RF=out.m3_exit_rf if out.m3_exit_rf>=0 else None,
        reached_RF=out.reached_rf,final_state=list(out.final_state),steps=out.steps,nfev=out.nfev,event_nodes=out.event_nodes,
        max_energy_error=out.max_energy_error,max_angular_momentum_change=out.max_j_error,max_map_bound=out.max_map_bound)


def launch(m,lab,pos,vel):
    inv=lab_to_centre(m,lab,0.) if pos else None
    if inv is not None and inv.status!='converged':return None,inv.message
    xy=inv.centre_state[:2] if pos else lab[:2]
    if np.linalg.norm(xy)>=1:return None,'initial centre outside audited field disk'
    velocity=lab[2:].copy()
    if vel:
        xi,H,dt=micromotion(m,xy,0.);J=np.eye(2)+H
        if np.linalg.eigvalsh(J)[0]<=1e-10 or np.linalg.cond(J)>1e8:return None,'nonregular velocity map'
        velocity=np.linalg.solve(J,velocity-dt)
    return np.r_[xy,velocity/G],''


def prepare():
    build_info=build();rows,archive=f.lab_starts();groups=[];labels=[]
    sources={str(p.relative_to(ROOT)).replace('\\','/'):c.sha(p) for p in (Path(__file__),SOURCE,ROOT/'scripts/pra_counterrotating_multipoles/derive_remaining_average.py',ROOT/'src/three_phase_trap/counterrotating.py')}
    for scheme in 'RS':
        for variant in ('n4','full'):
            m,_,_=f.model(scheme,variant);seen={}
            for pos in (0,1):
                for vel in (0,1):
                    launches=[]
                    for i,lab in enumerate(archive[:1024]):
                        y,error=launch(m,lab,pos,vel)
                        launches.append(dict(id=i,initial=y.tolist() if y is not None else None,error=error))
                    key=c.digest(launches)
                    if key not in seen:
                        name=f'{scheme}_{variant}_p{pos}v{vel}';seen[key]=name
                        cfg=dict(scheme=scheme,variant=variant,field_sha256=hashlib.sha256(c.packed(m).tobytes()).hexdigest(),coupling=m.coupling,
                            g_ref=G,horizon_RF=1000.,phase_rad=0.,rtol=2e-11,atol=2e-13,max_slow_step=.25,build=build_info,sources=sources,
                            launches_sha256=key,domain='strict |X|<=1; earlier centre exit makes reconstructed fate unknown',
                            model='X_ss=-(kappa/g_ref)^2/2*(Hc grad C + Hs grad S); no symmetry projection')
                        f.frozen(OUT/'groups'/name/'config.json',cfg);f.frozen(OUT/'groups'/name/'launches.json',launches)
                        groups.append(dict(name=name,scheme=scheme,variant=variant))
                    for event in (0,1):labels.append(dict(scheme=scheme,variant=variant,position_correction=pos,velocity_correction=vel,lab_event=event,group=seen[key]))
    protocol=dict(groups=groups,labels=labels,requests=32768,unique_integrations=len(groups)*1024,exact_state_deduplication=True,
        sources=sources,build=build_info,launch_source_sha256=c.sha(f.ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv'),
        control='replicate 0 for each unique group at half max slow step and tenfold tighter tolerances; expand affected groups if known net shift >1 pp or unknown status changes',
        interpretation='Partial combinations diagnostic only; leading averaged model is not full RF; formal forward map without later inverse assumption')
    f.frozen(OUT/'registry.json',protocol);print('M3 groups',len(groups),'unique jobs',len(groups)*1024,flush=True)


def job(group,cfg,initial,profile):
    folder=OUT/profile/group['name'];path=folder/f"outcomes/{initial['id']:04d}.json"
    fingerprint=c.digest(cfg)
    if path.exists():
        saved=c.read_json(path)
        if saved['config_sha256']!=fingerprint:raise RuntimeError('Averaged profile differs')
        return saved
    m,_,_=f.model(group['scheme'],group['variant'])
    if initial['initial'] is None:res=dict(centre_status='launch_unresolved',m3_status='launch_unresolved',centre_exit_RF=None,m3_exit_RF=None,reached_RF=0.)
    else:res=integrate(m,initial['initial'],step=cfg['max_slow_step'],rtol=cfg['rtol'],atol=cfg['atol'])
    res.update(id=initial['id'],replicate=initial['id']//256,config_sha256=fingerprint)
    c.atomic_json(path,res);return res


def run(profile='primary',workers=4):
    reg=c.read_json(OUT/'registry.json');library();jobs=[]
    if any(c.sha(ROOT/k)!=v for k,v in reg['sources'].items()):raise RuntimeError('Average source changed')
    for group in reg['groups']:
        folder=OUT/'groups'/group['name'];cfg=c.read_json(folder/'config.json');launches=c.read_json(folder/'launches.json')
        if c.digest(launches)!=cfg['launches_sha256']:raise RuntimeError('Initial states changed')
        if profile=='control':cfg=dict(cfg,max_slow_step=.125,rtol=2e-12,atol=2e-14);launches=launches[:256]
        f.frozen(OUT/profile/group['name']/'config.json',cfg)
        jobs.extend((group,cfg,x,profile) for x in launches)
    began=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(job,*j) for j in jobs]
        for n,future in enumerate(as_completed(futures),1):
            future.result()
            if n%1024==0 or n==len(jobs):
                value=dict(profile=profile,finished=n,total=len(jobs),wall_seconds=time.perf_counter()-began,workers=workers)
                c.atomic_json(OUT/f'progress_{profile}.json',value);print(value,flush=True)
    c.atomic_json(OUT/f'execution_{profile}.json',dict(jobs=len(jobs),wall_seconds=time.perf_counter()-began,workers=workers))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--profile',choices=['primary','control'],default='primary');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.prepare:prepare()
    if a.run:run(a.profile,a.workers)
