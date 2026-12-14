"""Stage G: fixed full-complex map controls and a conditional 250 V control.

Old projected/Yoshida results are comparison data, never production reuse.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import hashlib
from pathlib import Path
import time
import numpy as np
import ablation_replication_common as f
c=f.c;ROOT=f.ROOT;BASE=f.BASE;OUT=BASE/'remaining_claims'
V3=ROOT/'outputs/geometry_mechanism/geometry_v3'


def model(scheme,lam=1.,equal=False):
    if scheme in 'RS':
        m,field,U=f.model(scheme,'full')
        scale=lam/(np.sqrt(2) if equal and scheme=='S' else 1.)
        return replace(m,coupling=m.coupling*scale),U*scale
    field=c.read_json(BASE/'fields/legacy_fields.json')['P4_h50_D_full']
    co=np.array(field['cosine_real'])+1j*np.array(field['cosine_imag'])
    si=np.array(field['sine_real'])+1j*np.array(field['sine_imag'])
    if c.sha(ROOT/field['source'])!=field['source_sha256']:raise RuntimeError('D field source changed')
    from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
    return DimensionlessRFModel(co,si,c.read_json(BASE/'configs/protocol.json')['kappa_R0'],name='D_equal250'),250.


def prepare(extension=False):
    starts=np.loadtxt(V3/'starts.csv',delimiter=',',skiprows=1)[:1024]
    archive=np.loadtxt(ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv',delimiter=',',skiprows=1)[:1024]
    # V3 saved text may round the original starts; production uses its exact
    # parsed numbers for a paired method comparison. No approximate reuse.
    nodes=c.read_csv(BASE/'map_nodes.csv')
    if extension:
        decision=c.read_json(OUT/'analysis/map_extension_decision.json')
        nodes=decision['additional_nodes']
    sources=f.source_hashes();sources[Path(__file__).relative_to(ROOT).as_posix()]=c.sha(Path(__file__))
    sources[(V3/'starts.csv').relative_to(ROOT).as_posix()]=c.sha(V3/'starts.csv')
    cases=[]
    requests=[(n['node'],s,float(n['lambda_']),float(n['Emax_eV']),n.get('case_'+s,''),'map') for n in nodes for s in 'RS']
    if not extension:requests += [('equal250',s,1.,5.,'','hardware') for s in 'RSD']
    for node,s,lam,energy,oldcase,kind in requests:
        m,U=model(s,lam,kind=='hardware');ss=starts.copy() if kind=='map' else archive.copy()
        ss[:,2:]*=np.sqrt(energy/5.)
        rows=[dict(id=i,replicate=i//256,seed=121112+104729*(i//256),lab_x=x[0],lab_y=x[1],lab_vx_tau=x[2],lab_vy_tau=x[3]) for i,x in enumerate(ss)]
        cid=f'{kind}_{node}_{s}';folder=OUT/'rf'/cid;payload=c.csv_data(rows)
        cfg=dict(scheme=s,node=node,kind=kind,lambda_=lam,Emax_eV=energy,voltage_V=U,coupling=m.coupling,
            old_case=oldcase,field_sha256=hashlib.sha256(c.packed(m).tobytes()).hexdigest(),starts_sha256=hashlib.sha256(payload).hexdigest(),
            horizon_RF=1000.,start_RF=0.,phase_rad=0.,rtol=2e-10,atol=2e-12,max_step_RF=1/16,segment_endpoints_RF=[1000.],
            launch_protocol='fixed_lab',sources=sources)
        reused={}
        if lam==1 and energy==5 and s in 'RS' and np.array_equal(ss,archive) and not(kind=='hardware' and s=='S'):
            for i in range(1024):
                path=f.OLD/f'trajectories/{s}_full_{i:04d}.json'
                reused[str(i)]=dict(path=path.relative_to(ROOT).as_posix(),sha256=c.sha(path))
            old=c.read_json(f.OLD/'config.json')
            if old['models'][s]['coupling']!=m.coupling or any(old[k]!=cfg[k] for k in ('rtol','atol','max_step_RF')):raise RuntimeError('Reuse profile differs')
        f.frozen(folder/'config.json',cfg);f.frozen(folder/'starts.csv',payload)
        cases.append(dict(case_id=cid,reuse=reused,scheme=s,kind=kind,node=node))
    reg=dict(cases=cases,sources=sources,extension=extension,original_nodes_sha256=c.sha(BASE/'map_nodes.csv'),
        starts_exactly_equal_archive=bool(np.array_equal(starts,archive)),
        protocol='Full N48 complex R/S; D independent N48; continuous first outward crossing; four original scrambles',
        expansion_rule='If any scheme net shift >1 pp or R-S sign changes: add immediate lambda neighbours in that energy row once; any remaining discrepancy limits the whole map to legacy exploratory SM.')
    f.frozen(OUT/('registry_extension.json' if extension else 'registry_rf.json'),reg)
    print('prepared',len(cases),'cases; reuse',sum(len(x['reuse']) for x in cases),flush=True)


def registries():
    for name in ('registry_rf.json','registry_extension.json'):
        path=OUT/name
        if path.exists():yield c.read_json(path)


def outcome(case,i):
    if str(i) in case['reuse']:
        ref=case['reuse'][str(i)];path=ROOT/ref['path']
        if c.sha(path)!=ref['sha256']:raise RuntimeError('Reused outcome changed')
        x=c.read_json(path)
        return dict(status=x['status'],first_exit_RF=x['escape_RF'],reached_RF=x['reached_RF'],id=i,replicate=i//256,reused_source=ref['path'])
    return c.read_json(OUT/'rf'/case['case_id']/f'outcomes/{i:04d}.json')


def run(workers=4):
    c.library();jobs=[]
    for reg in registries():
        if any(c.sha(ROOT/k)!=v for k,v in reg['sources'].items()):raise RuntimeError('Execution source differs')
        for case in reg['cases']:
            folder=OUT/'rf'/case['case_id'];cfg=c.read_json(folder/'config.json');m,U=model(cfg['scheme'],cfg['lambda_'],cfg['kind']=='hardware')
            if hashlib.sha256(c.packed(m).tobytes()).hexdigest()!=cfg['field_sha256'] or c.sha(folder/'starts.csv')!=cfg['starts_sha256']:raise RuntimeError('Physical identity differs')
            for start in c.read_csv(folder/'starts.csv'):
                i=int(start['id'])
                if str(i) not in case['reuse'] and not c.terminal(folder/f'outcomes/{i:04d}.json',1000):jobs.append((folder,case['case_id'],cfg,m,start))
    began=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(c.run_job,*j) for j in jobs]
        for n,future in enumerate(as_completed(futures),1):
            future.result()
            if n%1024==0 or n==len(jobs):
                progress=dict(finished=n,total=len(jobs),wall_seconds=time.perf_counter()-began,workers=workers)
                c.atomic_json(OUT/'progress_rf.json',progress);print(progress,flush=True)
    number=len(list(OUT.glob('execution_rf_*.json')))+1
    c.atomic_json(OUT/f'execution_rf_{number:03d}.json',dict(new_jobs=len(jobs),wall_seconds=time.perf_counter()-began,workers=workers))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--extension',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.prepare:prepare(a.extension)
    if a.run:run(a.workers)
