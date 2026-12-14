"""Outcome-triggered D controls; original cap16 results remain primary."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import defaultdict
from pathlib import Path
import time
import run_synthetic as d
import analyze_synthetic as analysis
c=d.c
OUT=d.OUT / 'rf_addendum'


def main():
    cases=d.load()['cases'];effects=c.read_csv(d.OUT/'analysis/paired_effects.csv')
    needed={x['case_id']:'strongest tested coupling, all beta and paired pure baselines' for x in cases if 'strong_g2' in x['groups']}
    negatives=[r for r in effects if float(r['delta_RF_pp'])<0]
    for r in negatives:
        for rep in range(4):
            for beta in (0.,float(r['beta'])):
                case=analysis.select(cases,int(r['p']),int(r['n']),beta,g=float(r['g_scale']),eta=float(r['eta']),launch=r['launch_protocol'],rep=rep)
                needed[case['case_id']]='negative primary paired effect, preserved and numerically checked'
    existing={analysis.signature(x,False):x for x in cases if x['identity']['max_step_RF']==1/64 and set(x['groups'])&{'strong_cap64','cap64_control','C_addendum_cap64'}}
    design=[]
    for cid,reason in sorted(needed.items()):
        case=next(x for x in cases if x['case_id']==cid)
        same=existing.get(analysis.signature(case,False))
        design.append(dict(primary_case_id=cid,reason=reason,reused_control_case_id=same['case_id'] if same else None))
    frozen=dict(source_sha256=c.sha(Path(__file__)),negative_contrasts=negatives,cases=design,
                rule='all g2 panels plus every negative mean contrast and its pure baseline; reuse exact existing cap64 controls')
    d.frozen(OUT/'design.json',c.encode(frozen));c.library();jobs=[]
    for row in design:
        if row['reused_control_case_id']:continue
        case=next(x for x in cases if x['case_id']==row['primary_case_id']);cfg,model,starts=d.case_data(case)
        cfg=dict(cfg,max_step_RF=1/64,D_control_parent_config_sha256=c.digest(cfg),D_control_source_sha256=c.sha(Path(__file__)))
        folder=OUT/case['case_id']
        d.frozen(folder/'config.json',c.encode(cfg))
        for start in starts:
            if not c.terminal(folder/f"outcomes/{int(start['id']):04d}.json",1000.):jobs.append((folder,case['case_id'],cfg,model,start))
    began=time.perf_counter();cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(c.run_job,*job) for job in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%512==0 or count==len(jobs):
                progress=dict(finished_new=count,scheduled=len(jobs),wall_seconds=time.perf_counter()-began)
                c.atomic_json(OUT/'progress.json',progress);print(c.encode(progress).decode(),flush=True)
    caps=[];ids=[]
    for row in design:
        case=next(x for x in cases if x['case_id']==row['primary_case_id']);_,_,starts=d.case_data(case)
        refined=next((x for x in cases if x['case_id']==row['reused_control_case_id']),None)
        one={int(s['id']):d.outcome(case,int(s['id'])) for s in starts}
        two={int(s['id']):d.outcome(refined,int(s['id'])) if refined else c.read_json(OUT/case['case_id']/f"outcomes/{int(s['id']):04d}.json") for s in starts}
        i=case['identity'];f=i['field'];par=i['params']
        caps.append(dict(primary_case_id=case['case_id'],p=f['p'],n=f['n'],beta=f['beta'],g_scale=par['g_scale'],eta=par['eta'],
            launch_protocol=i['launch_protocol'],replicate=case['replicate'],points=256,
            net_difference_pp=100*(sum(x['status']=='retained' for x in two.values())-sum(x['status']=='retained' for x in one.values()))/256,
            status_disagreements=sum(one[k]['status']!=two[k]['status'] for k in one),
            unknown=sum(x['status'] not in analysis.KNOWN for x in list(one.values())+list(two.values()))))
        ids.extend(dict(primary_case_id=case['case_id'],id=k,status_cap16=one[k]['status'],status_cap64=two[k]['status'],
                        exit_cap16=one[k]['first_exit_RF'],exit_cap64=two[k]['first_exit_RF']) for k in one if one[k]['status']!=two[k]['status'])
    (OUT/'cap64_replicates.csv').write_bytes(c.csv_data(caps))
    if ids:(OUT/'disagreement_IDs.csv').write_bytes(c.csv_data(ids))
    aggregate=defaultdict(list)
    for row in caps:aggregate[(row['p'],row['n'],row['beta'],row['g_scale'],row['eta'],row['launch_protocol'])].append(row)
    combined=[dict(p=k[0],n=k[1],beta=k[2],g_scale=k[3],eta=k[4],launch_protocol=k[5],points=len(v)*256,
                   net_difference_pp=sum(r['net_difference_pp'] for r in v)/len(v),
                   status_disagreements=sum(r['status_disagreements'] for r in v),unknown=sum(r['unknown'] for r in v)) for k,v in aggregate.items()]
    (OUT/'cap64_aggregated.csv').write_bytes(c.csv_data(combined))
    audit=dict(status='PASS_WITH_TRAJECTORY_LIMITS' if all(abs(r['net_difference_pp'])<=1 and not r['unknown'] for r in combined) else 'REVIEW_REQUIRED',
        checked_outcomes=len(design)*256,new_RF_outcomes=len(jobs),reused_mandatory_controls=sum(bool(r['reused_control_case_id']) for r in design)*256,
        negative_contrasts=len(negatives),max_aggregated_net_difference_pp=max(abs(r['net_difference_pp']) for r in combined),
        individual_status_disagreements=len(ids),wall_seconds=time.perf_counter()-began,CPU_seconds=time.process_time()-cpu)
    c.atomic_json(OUT/'audit.json',audit);print(c.encode(audit).decode(),flush=True)


if __name__=='__main__':main()
