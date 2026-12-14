"""Stage F: independent new-12 replication and combined fixed-16 inference."""
from __future__ import annotations
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import numpy as np
from scipy.stats import t
import run_ablation_replication as r
from ablation_statistics import KNOWN,VALID,paired_replicate,summarize
f=r.f;c=f.c
OUT=f.OUT/'analysis'
CONTRASTS=[
    ('R_two_minus_n4','R','n4n8','R','n4'),('S_two_minus_n4','S','n4n8','S','n4'),
    ('R_full_minus_no8','R','full','R','no8'),('S_full_minus_no8','S','full','S','no8'),
    ('R_full_minus_two','R','full','R','n4n8'),('S_full_minus_two','S','full','S','n4n8'),
    *[(f'R_minus_S_{v}','R',v,'S',v) for v in f.VARIANTS]]
COHORTS={'original_4':range(4),'independent_new_12':range(4,16),'combined_16':range(16)}


def load_case(case):
    cfg,_,starts=r.case_data(case);outcomes={int(s['id']):r.outcome(case,int(s['id'])) for s in starts}
    if len(outcomes)!=256:raise RuntimeError('Missing/duplicate case ID')
    for identifier,value in outcomes.items():
        if value['id']!=identifier or value['replicate']!=case['replicate'] or value['seed']!=case['seed'] or not value['complete'] or value['status'] not in VALID:
            raise RuntimeError('Outcome provenance/status differs')
        if not case['reuse'] and (value['config_sha256']!=c.digest(cfg) or value['field_sha256']!=cfg['field_sha256']):raise RuntimeError('Config/field hash differs')
        if value['status']=='retained' and value['reached_RF']<1000-1e-7:raise RuntimeError('Premature censoring')
        if value['status']=='escaped' and (value['first_exit_RF'] is None or not 0<=value['first_exit_RF']<=1000 or abs(math.hypot(*value['final_state'][:2])-1)>1e-8):raise RuntimeError('RF event root differs')
    return case,cfg,starts,outcomes


def main():
    OUT.mkdir(parents=True,exist_ok=True);reg=r.load();cases=reg['cases']
    with ThreadPoolExecutor(max_workers=8) as pool:loaded=list(pool.map(load_case,cases,buffersize=8))
    lookup={(case['scheme'],case['variant'],case['replicate']):(case,cfg,starts,values) for case,cfg,starts,values in loaded}
    counts=[];individual=[]
    for case,cfg,starts,values in loaded:
        tally=Counter(v['status'] for v in values.values())
        counts.append(dict(case_id=case['case_id'],scheme=case['scheme'],variant=case['variant'],replicate=case['replicate'],seed=case['seed'],points=256,
            retained=tally['retained'],escaped=tally['escaped'],initial_exit=tally['initial_exit'],unknown=sum(v for k,v in tally.items() if k not in KNOWN),
            source='reused_original' if case['reuse'] else 'new_independent',field_sha256=cfg['field_sha256'],config_sha256=c.digest(cfg)))
        for start in starts:
            identifier=int(start['id']);v=values[identifier]
            individual.append(dict(case_id=case['case_id'],scheme=case['scheme'],variant=case['variant'],replicate=case['replicate'],seed=case['seed'],id=identifier,
                source='reused_original' if case['reuse'] else 'new_independent',status=v['status'],exit_RF=v['first_exit_RF'],reached_RF=v['reached_RF'],
                **{k:start[k] for k in ('lab_x','lab_y','lab_vx_tau','lab_vy_tau')},field_sha256=cfg['field_sha256'],config_sha256=c.digest(cfg),
                reference_time='tau=Omega*t; exit/reached in RF periods',velocity_unit='R*Omega'))
    rows=[];repstats=[];transitions=[]
    for name,st,vt,sb,vb in CONTRASTS:
        reps=[]
        for rep in range(16):
            ct,_,_,treatment=lookup[(st,vt,rep)];cb,_,_,baseline=lookup[(sb,vb,rep)]
            ts={i:v['status'] for i,v in treatment.items()};bs={i:v['status'] for i,v in baseline.items()}
            rec=dict(contrast=name,replicate=rep,seed=ct['seed'],treatment_case_id=ct['case_id'],baseline_case_id=cb['case_id'],**paired_replicate(ts,bs))
            reps.append(rec);repstats.append(rec)
            for identifier in ts:
                known=ts[identifier] in KNOWN and bs[identifier] in KNOWN
                transitions.append(dict(contrast=name,replicate=rep,seed=ct['seed'],id=identifier,source='original' if rep<4 else 'new_independent',
                    treatment_case_id=ct['case_id'],baseline_case_id=cb['case_id'],treatment_status=ts[identifier],baseline_status=bs[identifier],
                    rescued=known and ts[identifier]=='retained' and bs[identifier]!='retained',lost=known and bs[identifier]=='retained' and ts[identifier]!='retained',unresolved=not known))
        for cohort,ids in COHORTS.items():
            rows.append(dict(contrast=name,cohort=cohort,treatment_scheme=st,treatment_variant=vt,baseline_scheme=sb,baseline_variant=vb,
                primary_independent_replication=name=='R_two_minus_n4' and cohort=='independent_new_12',
                **summarize([reps[rep] for rep in ids]),CI_scope='pointwise paired Student-t across independent scrambles; no IID Bernoulli/familywise claim',
                equivalence_claim=False))
    field_summary=[]
    for scheme in 'RS':
        for variant in f.VARIANTS:
            for cohort,ids in COHORTS.items():
                subset=[x for x in counts if x['scheme']==scheme and x['variant']==variant and x['replicate'] in ids]
                unknown=sum(x['unknown'] for x in subset);values=np.array([100*x['retained']/256 for x in subset])
                n=len(values);mean=float(values.mean());half=float(t.ppf(.975,n-1)*values.std(ddof=1)/math.sqrt(n))
                field_summary.append(dict(scheme=scheme,variant=variant,cohort=cohort,points=n*256,replicates=n,retained=sum(x['retained'] for x in subset),
                    escaped=sum(x['escaped'] for x in subset),initial_exit=sum(x['initial_exit'] for x in subset),unknown=unknown,
                    retention_pct=mean if not unknown else None,CI95_low_pct=mean-half if not unknown else None,CI95_high_pct=mean+half if not unknown else None,
                    retained_lower_pct=100*sum(x['retained'] for x in subset)/(n*256),retained_upper_pct=100*sum(x['retained']+x['unknown'] for x in subset)/(n*256)))
    for name,value in [('replicates',counts),('individual_outcomes',individual),('paired_replicates',repstats),('paired_ID_transitions',transitions),('paired_effects',rows),('field_summary',field_summary)]:
        (OUT/f'{name}.csv').write_bytes(c.csv_data(value))
    unknown=sum(x['unknown'] for x in counts)
    audit=dict(status='PRIMARY_COMPLETE' if unknown==0 else 'PRIMARY_COMPLETE_WITH_UNRESOLVED',primary_outcomes=len(individual),new_independent_outcomes=sum(x['source']=='new_independent' for x in individual),
        reused_original_outcomes=sum(x['source']=='reused_original' for x in individual),fields=8,points_per_field=4096,replicates_per_field=16,
        independent_new_replicates=12,unknown=unknown,initial_exit=sum(x['initial_exit'] for x in counts),paired_contrasts=10,
        independent_test_scope='R two-mode minus n4 on the frozen 12 unseen scrambles; all 16 also reported; no stopping on CI sign',
        full_two_mode_scope='CI including zero never establishes equivalence; no equivalence margin or TOST was designed',
        source_sha256=c.sha(Path(__file__)))
    c.atomic_json(OUT/'primary_audit.json',audit);print(c.encode(audit).decode(),flush=True)


if __name__=='__main__':main()
