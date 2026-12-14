"""Stage E full-complex N48 RF, matched leading, fixed lab launches."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import math
from pathlib import Path
import time
import numpy as np
import build_geometry_fem as e
from analyze_geometry_fields import quadratures,voltage
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
c=e.c
OUT=e.OUT/'RF'


def model(rod,h,scheme,order=48):
    q=quadratures(rod,h,order,scheme);U=voltage(rod)*(math.sqrt(2) if scheme=='S' else 1.)
    coupling=c.read_json(e.BASE/'configs/protocol.json')['kappa_R0']*(U/250.)
    return DimensionlessRFModel(q.cosine,q.sine,coupling),U


def prepare():
    canonical={r['case_id']:r['identity'] for r in c.read_json(e.BASE/'canonical_cases.json')}
    requests=[r for r in c.read_csv(e.BASE/'design.csv') if r['series']=='FEM_geometry']
    starts=c.read_csv(e.BASE/'starts/ablation_lab.csv')[:1024]
    archive=np.loadtxt(e.ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    material=np.array([[float(r[k]) for k in ('x_R','y_R','vx_Romega','vy_Romega')] for r in starts])
    if not np.array_equal(material,archive[:1024]):raise RuntimeError('Frozen/archival lab starts differ')
    cases=[]
    for r in requests:
        cid=r['case_id'];identity=canonical[cid];f=identity['field'];rod=f['rod_radius_mm'];h=f['mesh_um'];scheme=f['scheme'];rep=int(r['replicate'])
        m,U=model(rod,h,scheme);rows=[]
        for s in starts:
            if int(s['replicate'])!=rep:continue
            rows.append(dict(id=int(s['id']),replicate=rep,seed=int(s['seed']),
                lab_x=float(s['x_R']),lab_y=float(s['y_R']),lab_vx_tau=float(s['vx_Romega']),lab_vy_tau=float(s['vy_Romega'])))
        data=c.csv_data(rows);fieldhash=__import__('hashlib').sha256(c.packed(m).tobytes()).hexdigest()
        cfg=dict(frozen_case_id=cid,rod_radius_mm=rod,mesh_um=h,scheme=scheme,order=48,voltage_V=U,coupling=m.coupling,
            field_sha256=fieldhash,starts_sha256=__import__('hashlib').sha256(data).hexdigest(),
            start_RF=0.,horizon_RF=1000.,rtol=2e-10,atol=2e-12,max_step_RF=1/16,segment_endpoints_RF=[1000.],
            launch_protocol='fixed_lab',time_unit='RF_periods',velocity_unit='R*Omega',
            field_source_sha256=c.sha(e.folder(rod,h)/'N48.json'),source_sha256=c.sha(Path(__file__)),
            backend_sha256=c.sha(e.ROOT/'outputs/article_control_study/v6/build/dop853_n48.dll'))
        folder=OUT/f'cases/{cid}';e.frozen(folder/'config.json',cfg)
        if (folder/'starts.csv').exists():
            if (folder/'starts.csv').read_bytes()!=data:raise RuntimeError('RF starts changed')
        else:(folder/'starts.csv').write_bytes(data)
        reuse={}
        if rod==1.5 and h==50:
            olddir=e.ROOT/'outputs/long_time_confinement/v1/ablation_h50_cap16_N1000'
            old=c.read_json(olddir/'config.json');legacy=c.read_json(e.BASE/'fields/legacy_fields.json')[f'P4_h50_{scheme}_full']
            expected=np.array(legacy['cosine_real'])+1j*np.array(legacy['cosine_imag'])
            sine=np.array(legacy['sine_real'])+1j*np.array(legacy['sine_imag'])
            if not np.array_equal(m.cosine,expected) or not np.array_equal(m.sine,sine) or m.coupling!=old['models'][scheme]['coupling']:
                raise RuntimeError('Exact baseline RF reuse failed')
            if old['dll_sha256']!=cfg['backend_sha256'] or old['max_step_RF']!=cfg['max_step_RF'] or old['rtol']!=cfg['rtol'] or old['atol']!=cfg['atol']:
                raise RuntimeError('Baseline backend/tolerance differs')
            if old['start_sha256']!=__import__('hashlib').sha256(archive.tobytes()).hexdigest():raise RuntimeError('Baseline start hash differs')
            for s in rows:
                path=olddir/f"trajectories/{scheme}_full_{s['id']:04d}.json"
                value=c.read_json(path)
                if value['id']!=s['id'] or value['replicate']!=rep or value['config_hash']!=__import__('hashlib').sha256(__import__('json').dumps(old,sort_keys=True).encode()).hexdigest():raise RuntimeError('Baseline outcome identity differs')
                reuse[str(s['id'])]=dict(path=path.relative_to(e.ROOT).as_posix(),sha256=c.sha(path))
        cases.append(dict(case_id=cid,rod_radius_mm=rod,mesh_um=h,scheme=scheme,replicate=rep,reuse=reuse))
    e.frozen(OUT/'registry.json',dict(cases=cases,source_sha256=c.sha(Path(__file__)),unique_cases=len(cases),points=16384,
        reused=sum(len(r['reuse']) for r in cases),voltage_reference_mesh_um=50,native_selection_sha256=c.sha(e.BASE/'native_diagnostic_ids.csv')))
    print(c.encode(dict(cases=len(cases),points=16384,reused=sum(len(r['reuse']) for r in cases))).decode())


def load():
    registry=c.read_json(OUT/'registry.json')
    if registry['source_sha256']!=c.sha(Path(__file__)):raise RuntimeError('RF execution source changed')
    return registry


def outcome(case,identifier):
    old=case['reuse'].get(str(identifier))
    if old:
        path=e.ROOT/old['path']
        if c.sha(path)!=old['sha256']:raise RuntimeError('Reused RF changed')
        row=c.read_json(path)
        return dict(case_id=case['case_id'],id=identifier,status=row['status'],reached_RF=row['reached_RF'],
                    first_exit_RF=row['escape_RF'],final_state=row['state'],complete=True,reused_source=old['path'])
    return c.read_json(OUT/f"cases/{case['case_id']}/outcomes/{identifier:04d}.json")


def run():
    registry=load();c.library();jobs=[]
    for case in registry['cases']:
        folder=OUT/f"cases/{case['case_id']}";cfg=c.read_json(folder/'config.json')
        if c.sha(folder/'starts.csv')!=cfg['starts_sha256']:raise RuntimeError('RF launch hash differs')
        m,_=model(case['rod_radius_mm'],case['mesh_um'],case['scheme'])
        for s in c.read_csv(folder/'starts.csv'):
            identifier=int(s['id'])
            if str(identifier) not in case['reuse'] and not c.terminal(folder/f'outcomes/{identifier:04d}.json',1000.):jobs.append((folder,case['case_id'],cfg,m,s))
    began=time.perf_counter();cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(c.run_job,*job) for job in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%256==0 or count==len(jobs):
                p=dict(finished_new=count,scheduled=len(jobs),wall_seconds=time.perf_counter()-began)
                c.atomic_json(OUT/'progress.json',p);print(c.encode(p).decode(),flush=True)
    c.atomic_json(OUT/'execution.json',dict(new_jobs=len(jobs),reused=registry['reused'],wall_seconds=time.perf_counter()-began,CPU_seconds=time.process_time()-cpu,workers=4))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');args=p.parse_args()
    if args.prepare:prepare()
    if args.run:run()
