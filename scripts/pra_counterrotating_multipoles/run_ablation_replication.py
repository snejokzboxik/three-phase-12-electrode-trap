"""Stage F fixed 16-scramble cohort; exact reuse of the first four only."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import numpy as np
import ablation_replication_common as f
c=f.c;OUT=f.OUT


def prepare():
    protocol=c.read_json(f.BASE/'configs/protocol.json')
    if protocol['ablation']['replicates']!=16 or protocol['ablation']['stopping_rule']!='fixed_4096_per_field_no_stopping_on_CI_sign':raise RuntimeError('Frozen stopping rule differs')
    starts,archive=f.lab_starts();requests=[r for r in c.read_csv(f.BASE/'design.csv') if r['series']=='ablation_16_replicates']
    identities={r['case_id']:r['identity'] for r in c.read_json(f.BASE/'canonical_cases.json')}
    old=c.read_json(f.OLD/'config.json');oldhash=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
    if old['start_sha256']!=hashlib.sha256(archive.tobytes()).hexdigest():raise RuntimeError('Archived numerical start hash differs')
    sources=f.source_hashes();sources[Path(__file__).relative_to(f.ROOT).as_posix()]=c.sha(Path(__file__))
    cases=[]
    for request in requests:
        cid=request['case_id'];identity=identities[cid];key=identity['field']['existing_field_id']
        field=c.read_json(f.BASE/'fields/legacy_fields.json')[key];scheme=field['scheme'];variant=field['variant'];rep=int(request['replicate'])
        m,field,U=f.model(scheme,variant);rows=[]
        for r in starts:
            if int(r['replicate'])==rep:
                rows.append(dict(id=int(r['id']),replicate=rep,seed=int(r['seed']),
                    lab_x=float(r['x_R']),lab_y=float(r['y_R']),lab_vx_tau=float(r['vx_Romega']),lab_vy_tau=float(r['vy_Romega'])))
        data=c.csv_data(rows)
        cfg=dict(frozen_case_id=cid,scheme=scheme,variant=variant,field_id=key,mesh_um=50,order=48,voltage_V=U,coupling=m.coupling,
            field_sha256=hashlib.sha256(c.packed(m).tobytes()).hexdigest(),complex_payload_sha256=field['packed_complex_sha256'],
            starts_sha256=hashlib.sha256(data).hexdigest(),start_template_sha256=identity['start_template_sha256'],
            source_sha256=sources,start_RF=0.,phase_rad=0.,horizon_RF=1000.,rtol=2e-10,atol=2e-12,max_step_RF=1/16,
            segment_endpoints_RF=[1000.],launch_protocol='fixed_lab',time_unit='RF_periods',velocity_unit='R*Omega',
            points=256,replicate=rep,seed=int(request['seed']))
        if identity['field']['payload_sha256']!=cfg['complex_payload_sha256'] or identity['backend_sha256']!=sources['outputs/article_control_study/v6/build/dop853_n48.dll']:
            raise RuntimeError('Canonical field/backend identity differs')
        if identity['params']['voltage_V']!=U or identity['seed']!=cfg['seed']:raise RuntimeError('Canonical launch/voltage differs')
        folder=OUT/f'cases/{cid}';f.frozen(folder/'config.json',cfg);f.frozen(folder/'starts.csv',data)
        reused={}
        if rep<4:
            if any(old[k]!=cfg[k] for k in ('rtol','atol','max_step_RF')) or old['horizon_RF']!=1000 or old['dll_sha256']!=identity['backend_sha256']:
                raise RuntimeError('Legacy production profile differs')
            if old['models'][scheme]['coupling']!=m.coupling or old['models'][scheme]['voltage_V']!=U:raise RuntimeError('Legacy coupling differs')
            full,_,_=f.model(scheme,'full')
            cc=np.zeros_like(full.cosine);ss=np.zeros_like(full.sine)
            keep=[4] if variant=='n4' else [4,8] if variant=='n4n8' else [k for k in range(49) if variant!='no8' or k!=8]
            cc[keep]=full.cosine[keep];ss[keep]=full.sine[keep]
            if not np.array_equal(cc,m.cosine) or not np.array_equal(ss,m.sine):raise RuntimeError('Actual archived field mask differs')
            if hashlib.sha256(np.r_[full.cosine,full.sine].tobytes()).hexdigest()!=old['models'][scheme]['field_sha256']:raise RuntimeError('Legacy full FEM field differs')
            for r in rows:
                path=f.OLD/f"trajectories/{scheme}_{variant}_{r['id']:04d}.json";value=c.read_json(path)
                if value['config_hash']!=oldhash or value['id']!=r['id'] or value['replicate']!=rep or value['scheme']!=scheme or value['variant']!=variant:
                    raise RuntimeError('Archived outcome identity differs')
                if len(value['history'])!=1 or value['history'][0]['horizon_RF']!=1000:raise RuntimeError('Legacy absolute-clock interval differs')
                if value['status']=='retained' and value['reached_RF']<1000-1e-7:raise RuntimeError('Legacy premature censoring')
                reused[str(r['id'])]=dict(path=path.relative_to(f.ROOT).as_posix(),sha256=c.sha(path))
        cases.append(dict(case_id=cid,scheme=scheme,variant=variant,replicate=rep,seed=cfg['seed'],reuse=reused))
    if len(cases)!=128 or sum(len(x['reuse']) for x in cases)!=8192:raise RuntimeError('Fixed F budget differs')
    numeric=dict(replicates=[4,5,6,7],points_per_field=1024,fields='all eight',profiles=['h50_cap64','h35_cap16'],
        selected_before_new_RF_outcomes=True,
        extension_rule='expand only affected field/profile to all 16 replicas if net retention shift >1 pp or any numerical_error; preserve primary results')
    reg=dict(cases=cases,primary_points=32768,reused_primary=8192,new_primary=24576,independent_new_scrambles=12,
        stopping_rule='all 16 for every field; no stopping or extension on CI sign',sources=sources,
        design_sha256=c.sha(f.BASE/'design.csv'),starts_sha256=c.sha(f.BASE/'starts/ablation_lab.csv'),seeds_sha256=c.sha(f.BASE/'seeds.csv'),
        parent_manifests={s:c.sha(f.BASE/p) for s,p in [('A','MANIFEST_SHA256.json'),('B','analysis/theory/MANIFEST_SHA256_theory.json'),
            ('C','pilot/MANIFEST_SHA256_stage_C.json'),('D','synthetic/MANIFEST_SHA256_stage_D.json'),('E','geometry_fem/MANIFEST_SHA256_stage_E.json')]},
        numerical_control_design=numeric)
    f.frozen(OUT/'registry.json',reg)
    print(c.encode({k:v for k,v in reg.items() if k not in ('cases','sources','parent_manifests')}).decode(),flush=True)


def load():
    reg=c.read_json(OUT/'registry.json')
    if any(c.sha(f.ROOT/name)!=value for name,value in reg['sources'].items()):raise RuntimeError('Frozen F execution source differs')
    for name,key in [('design.csv','design_sha256'),('starts/ablation_lab.csv','starts_sha256'),('seeds.csv','seeds_sha256')]:
        if c.sha(f.BASE/name)!=reg[key]:raise RuntimeError('Frozen F design/starts/seeds differ')
    return reg


def case_data(case):
    folder=OUT/f"cases/{case['case_id']}";cfg=c.read_json(folder/'config.json')
    if c.sha(folder/'starts.csv')!=cfg['starts_sha256']:raise RuntimeError('Materialized starts changed')
    m,_,_=f.model(case['scheme'],case['variant'])
    if hashlib.sha256(c.packed(m).tobytes()).hexdigest()!=cfg['field_sha256'] or m.coupling!=cfg['coupling']:
        raise RuntimeError('Actual RF model changed')
    return cfg,m,c.read_csv(folder/'starts.csv')


def outcome(case,identifier):
    reused=case['reuse'].get(str(identifier))
    if reused:
        path=f.ROOT/reused['path']
        if c.sha(path)!=reused['sha256']:raise RuntimeError('Reused outcome changed')
        old=c.read_json(path)
        return dict(case_id=case['case_id'],id=identifier,replicate=case['replicate'],seed=case['seed'],status=old['status'],
                    reached_RF=old['reached_RF'],first_exit_RF=old['escape_RF'],final_state=old['state'],complete=True,reused_source=reused['path'])
    return c.read_json(OUT/f"cases/{case['case_id']}/outcomes/{identifier:04d}.json")


def run(workers=4):
    reg=load();c.library();jobs=[]
    for case in reg['cases']:
        if case['reuse']:continue
        cfg,m,starts=case_data(case);folder=OUT/f"cases/{case['case_id']}"
        for start in starts:
            if not c.terminal(folder/f"outcomes/{int(start['id']):04d}.json",1000.):jobs.append((folder,case['case_id'],cfg,m,start))
    began=time.perf_counter();cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(c.run_job,*j) for j in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%512==0 or count==len(jobs):
                value=dict(finished_new=count,scheduled=len(jobs),wall_seconds=time.perf_counter()-began,workers=workers)
                c.atomic_json(OUT/'progress.json',value);print(c.encode(value).decode(),flush=True)
    number=len(list(OUT.glob('execution_*.json')))+1
    c.atomic_json(OUT/f'execution_{number:03d}.json',dict(new_jobs=len(jobs),wall_seconds=time.perf_counter()-began,
        CPU_seconds=time.process_time()-cpu,workers=workers,python=platform.python_version(),source_sha256=c.sha(Path(__file__))))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.prepare:prepare()
    if args.run:run(args.workers)
