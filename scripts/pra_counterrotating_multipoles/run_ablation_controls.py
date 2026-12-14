"""Stage F preselected new-scramble mesh and step controls; no primary replacement."""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
from pathlib import Path
import time
import numpy as np
import run_ablation_replication as r
f=r.f;c=f.c
OUT=f.OUT/'controls'
PROFILES={'h50_cap64':(50,1/64),'h35_cap16':(35,1/16)}


def control_config(case,profile):
    original,_,starts=r.case_data(case);mesh,cap=PROFILES[profile]
    model,field,U=f.model(case['scheme'],case['variant'],mesh)
    cfg=dict(original,mesh_um=mesh,max_step_RF=cap,field_id=f"P4_h{mesh}_{case['scheme']}_{case['variant']}",
        field_sha256=hashlib.sha256(c.packed(model).tobytes()).hexdigest(),complex_payload_sha256=field['packed_complex_sha256'],
        control_profile=profile,parent_config_sha256=c.digest(original),control_source_sha256=c.sha(Path(__file__)))
    if model.coupling!=original['coupling'] or U!=original['voltage_V']:raise RuntimeError('Mesh control retuned physical voltage')
    return cfg,model,starts


def run(extend=False,workers=4):
    registry=r.load();initial=set(registry['numerical_control_design']['replicates'])
    design=dict(source_sha256=c.sha(Path(__file__)),profiles=PROFILES,initial_replicates=sorted(initial),
        extension_rule=registry['numerical_control_design']['extension_rule'],
        initial_points=16384,selection='four first NEW replicas, all eight fields, fixed before outcomes; primary cohort remains fixed at 16')
    f.frozen(OUT/'design.json',design)
    required=set()
    if extend:
        decision=c.read_json(OUT/'extension_decision.json')
        required={(x['scheme'],x['variant'],x['profile']) for x in decision['affected']}
    jobs=[];c.library()
    for case in registry['cases']:
        for profile in PROFILES:
            if (not extend and case['replicate'] not in initial) or (extend and (case['scheme'],case['variant'],profile) not in required):continue
            cfg,model,starts=control_config(case,profile);folder=OUT/profile/case['case_id']
            f.frozen(folder/'config.json',cfg)
            for start in starts:
                if not c.terminal(folder/f"outcomes/{int(start['id']):04d}.json",1000.):jobs.append((folder,case['case_id'],cfg,model,start))
    began=time.perf_counter();cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(c.run_job,*job) for job in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%512==0 or count==len(jobs):
                progress=dict(finished_new=count,scheduled=len(jobs),extension=extend,wall_seconds=time.perf_counter()-began,workers=workers)
                c.atomic_json(OUT/'progress.json',progress);print(c.encode(progress).decode(),flush=True)
    number=len(list(OUT.glob('execution_*.json')))+1
    c.atomic_json(OUT/f'execution_{number:03d}.json',dict(new_jobs=len(jobs),extension=extend,wall_seconds=time.perf_counter()-began,CPU_seconds=time.process_time()-cpu,workers=workers))


def analyze():
    registry=r.load();initial=set(registry['numerical_control_design']['replicates']);rows=[];ids=[]
    for case in registry['cases']:
        cfg,_,starts=r.case_data(case)
        for profile in PROFILES:
            folder=OUT/profile/case['case_id']
            if not (folder/'config.json').exists():continue
            config=c.read_json(folder/'config.json');before={int(s['id']):r.outcome(case,int(s['id'])) for s in starts}
            after={int(s['id']):c.read_json(folder/f"outcomes/{int(s['id']):04d}.json") for s in starts}
            for identifier,value in after.items():
                if not value['complete'] or value['config_sha256']!=c.digest(config) or value['id']!=identifier or value['seed']!=case['seed']:
                    raise RuntimeError('Control checkpoint provenance differs')
            known={'retained','escaped','initial_exit'}
            shift=100*(sum(x['status']=='retained' for x in after.values())-sum(x['status']=='retained' for x in before.values()))/256
            rows.append(dict(scheme=case['scheme'],variant=case['variant'],replicate=case['replicate'],profile=profile,points=256,
                net_shift_pp=shift,status_disagreements=sum(before[i]['status']!=after[i]['status'] for i in before),
                unresolved=sum(x['status'] not in known for x in list(before.values())+list(after.values())),
                case_id=case['case_id'],seed=case['seed']))
            ids.extend(dict(scheme=case['scheme'],variant=case['variant'],replicate=case['replicate'],profile=profile,id=i,seed=case['seed'],
                primary_status=before[i]['status'],control_status=after[i]['status'],primary_exit_RF=before[i]['first_exit_RF'],control_exit_RF=after[i]['first_exit_RF'])
                for i in before if before[i]['status']!=after[i]['status'])
    groups=defaultdict(list)
    for row in rows:
        if row['replicate'] in initial:groups[(row['scheme'],row['variant'],row['profile'])].append(row)
    affected=[]
    for key,group in groups.items():
        if len(group)!=4:raise RuntimeError('Initial control design not completed')
        delta=float(np.mean([x['net_shift_pp'] for x in group]));unknown=sum(x['unresolved'] for x in group)
        if abs(delta)>1 or unknown:affected.append(dict(scheme=key[0],variant=key[1],profile=key[2],initial_net_shift_pp=delta,initial_unresolved=unknown))
    f.frozen(OUT/'extension_decision.json',dict(affected=affected,run=bool(affected),rule='any initial four-rep field/profile |net shift|>1 pp or unknown; primary 16 unchanged'))
    groups=defaultdict(list)
    for row in rows:groups[(row['scheme'],row['variant'],row['profile'])].append(row)
    aggregate=[dict(scheme=k[0],variant=k[1],profile=k[2],replicates=len(v),points=256*len(v),
        net_shift_pp=float(np.mean([r['net_shift_pp'] for r in v])),status_disagreements=sum(r['status_disagreements'] for r in v),unresolved=sum(r['unresolved'] for r in v)) for k,v in groups.items()]
    for name,value in [('replicates',rows),('aggregated',aggregate)]: (OUT/f'{name}.csv').write_bytes(c.csv_data(value))
    if ids:(OUT/'disagreement_IDs.csv').write_bytes(c.csv_data(ids))
    complete=all(len(groups[(x['scheme'],x['variant'],x['profile'])])==16 for x in affected)
    audit=dict(status='PASS_WITH_TRAJECTORY_LIMITS' if complete and all(abs(x['net_shift_pp'])<=1 and not x['unresolved'] for x in aggregate) else 'EXTENSION_REQUIRED' if not complete else 'COMPLETE_WITH_NUMERICAL_LIMITS',
        outcomes=len(rows)*256,initial_outcomes=16384,extension_profiles=len(affected),extension_complete=complete,
        max_absolute_net_shift_pp=max(abs(x['net_shift_pp']) for x in aggregate),
        status_disagreements=len(ids),unresolved=sum(x['unresolved'] for x in rows),
        scope='specified profile/scramble subset, not a rigorous bound on all possible field or trajectory errors',source_sha256=c.sha(Path(__file__)))
    c.atomic_json(OUT/'audit.json',audit);print(c.encode(audit).decode(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--extend',action='store_true');p.add_argument('--analyze',action='store_true');p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.run or args.extend:run(args.extend,args.workers)
    if args.analyze:analyze()
