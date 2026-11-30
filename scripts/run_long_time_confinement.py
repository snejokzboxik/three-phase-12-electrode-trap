"""Auditable finite-horizon RF runs; new files only, with absorbing exits.

Production: --study matched --horizon 100000 --workers 6
Each job is checkpointed at every requested horizon. Interrupted jobs resume
with their absolute RF clock; completed escapes are never reinjected.
"""
from pathlib import Path
import sys,os,json,hashlib,time,argparse,platform
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import replace
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_acceptance_v12 as old
from three_phase_trap.compiled_acceptance import compiled_segment,library
BASE=ROOT/'outputs/long_time_confinement/v1'

def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def models(protocol='matched',mesh=50):
    specs,_=old._make_model_specs(['A','B','C'],[mesh],[1.],protocol,4,0)
    old._init_worker(specs,{})
    return {s:next((m,p) for m,p in old._WORKER_MODELS.values() if p['kind']==k) for s,k in zip('RSD','ABC')}

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['matched','ablation','validation','coupling'],default='matched')
    p.add_argument('--workers',type=int,default=6);p.add_argument('--horizon',type=float,default=100000)
    p.add_argument('--max-step',type=float,default=1/16);p.add_argument('--mesh',type=int,default=50)
    a=p.parse_args(); starts=np.loadtxt(BASE/'source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    ms=models(mesh=a.mesh); library()
    jobs=[]
    if a.study=='matched':
        jobs=[(s,'full',i,m) for i in range(2048) for s,(m,_) in ms.items()]
    elif a.study=='ablation':
        # Same first four Sobol replicates as the historical ablation, all
        # four fields recomputed by the same backend and integration controls.
        for s in 'RS':
            m=ms[s][0]
            for variant,keep in [('n4',[4]),('n4n8',[4,8]),('full',list(range(49))),('no8',[n for n in range(49) if n!=8])]:
                c=np.zeros_like(m.cosine);v=np.zeros_like(m.sine)
                c[keep]=m.cosine[keep];v[keep]=m.sine[keep]
                mm=replace(m,cosine=c,sine=v,name=s+variant)
                jobs.extend((s,variant,i,mm) for i in range(1024))
    elif a.study=='coupling':
        for s in 'RS':
            m=ms[s][0]
            for scale in [.5,.75,1.,1.25,1.5]:
                mm=replace(m,coupling=m.coupling*scale)
                jobs.extend((s,str(scale),i,mm) for i in range(256))
    else:
        # Prespecified from the imported archive, before inspecting new runs:
        # per scheme and replicate, first retained ID and first two late exits
        # (ranked by ID). This is a diagnostic, outcome-enriched subset, not
        # an unbiased estimate of population fractions.
        import csv
        rows=list(csv.DictReader((BASE/'source_archive/matched_simd_s32_n2048_N100000.csv').open()))
        for s in 'RSD':
            for rep in range(8):
                rr=[r for r in rows if r['scheme']==s and int(r['replicate'])==rep]
                ids=sorted(int(r['id']) for r in rr if int(r['status'])==0)[:1]
                ids+=sorted(int(r['id']) for r in rr if float(r['exit_rf'])>1000)[:2]
                jobs.extend((s,'full',i,ms[s][0]) for i in sorted(set(ids)))
    tag=f'{a.study}_h{a.mesh}_cap{round(1/a.max_step)}_N{int(a.horizon)}'
    folder=BASE/tag
    config=dict(study=a.study,horizon_RF=a.horizon,max_step_RF=a.max_step,rtol=2e-10,atol=2e-12,
        mesh=a.mesh,njobs=len(jobs),start_sha256=hashlib.sha256(starts.tobytes()).hexdigest(),
        models={s:dict(coupling=m.coupling,voltage_V=spec['voltage_V'],field_sha256=hashlib.sha256(np.r_[m.cosine,m.sine].tobytes()).hexdigest()) for s,(m,spec) in ms.items()},
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        dll_sha256=hashlib.sha256((ROOT/'outputs/article_control_study/v6/build/dop853_n48.dll').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),workers=a.workers)
    config_hash=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    cp=folder/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=config: raise RuntimeError('Frozen configuration differs; use a new folder')
    atomic(cp,config)
    horizons=sorted(set([x for x in [1000,3000,10000,30000,100000] if x<a.horizon]+[a.horizon]))
    began=time.perf_counter(); finished=0
    def run(job):
        s,variant,i,m=job;path=folder/'trajectories'/f'{s}_{variant}_{i:04d}.json'
        row=json.loads(path.read_text()) if path.exists() else dict(scheme=s,variant=variant,id=i,replicate=i//256,
            config_hash=config_hash,status='retained',reached_RF=0.,escape_RF=None,state=starts[i].tolist(),history=[],seconds=0.)
        if row['config_hash']!=config_hash:raise RuntimeError('Checkpoint configuration mismatch')
        if row['status']!='retained' or row['reached_RF']>=a.horizon-1e-7:return row
        for end in horizons:
            if end<=row['reached_RF']+1e-7:continue
            tick=time.perf_counter()
            r,stats=compiled_segment(m,row['state'],row['reached_RF'],end,max_step_rf=a.max_step,samples_per_rf=1)
            row.update(status=r.status,reached_RF=r.reached_period,escape_RF=r.escape_period,state=r.final_state.tolist(),seconds=row['seconds']+time.perf_counter()-tick)
            row['history'].append(dict(horizon_RF=end,status=r.status,reached_RF=r.reached_period,escape_RF=r.escape_period,steps=stats['steps'],nfev=r.nfev,hidden_exit=stats['hidden_exit'],max_radius=r.max_radius_sampled_rho))
            atomic(path,row)
            if r.status!='retained':break
        return row
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(run,j) for j in jobs]
        for f in as_completed(futures):
            f.result();finished+=1
            if finished%128==0 or finished==len(jobs):
                progress=dict(finished=finished,total=len(jobs),elapsed_seconds=time.perf_counter()-began)
                atomic(folder/'progress.json',progress);print(json.dumps(progress),flush=True)
    atomic(folder/'completed.json',dict(elapsed_seconds=time.perf_counter()-began,total=finished))

if __name__=='__main__':main()
