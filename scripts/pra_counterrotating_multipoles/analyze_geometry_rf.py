"""Stage E RF and native diagnostics with paired scramble uncertainty."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import numpy as np
from scipy.stats import t
import run_geometry_rf as r
c=r.c;e=r.e
OUT=e.OUT/'analysis'
KNOWN={'retained','escaped','initial_exit'}


def interval(v):
    v=np.asarray(v,float);mean=float(v.mean());half=float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/math.sqrt(len(v)))
    return mean,mean-half,mean+half


def load_case(case):
    folder=r.OUT/f"cases/{case['case_id']}";cfg=c.read_json(folder/'config.json');starts=c.read_csv(folder/'starts.csv')
    data={int(s['id']):r.outcome(case,int(s['id'])) for s in starts}
    for identifier,row in data.items():
        if row['id']!=identifier or not row['complete']:raise RuntimeError('RF case incomplete')
        if row['status']=='retained' and row['reached_RF']<1000-1e-7:raise RuntimeError('RF prematurely censored')
        if row['status']=='escaped' and abs(np.linalg.norm(row['final_state'][:2])-1)>1e-8:raise RuntimeError('RF event root differs')
        if not case['reuse'] and row['config_sha256']!=c.digest(cfg):raise RuntimeError('RF case configuration differs')
    return case,cfg,starts,data


def main():
    OUT.mkdir(parents=True,exist_ok=True);cases=r.load()['cases'];table=[];raw=[];transitions=[];pairs=[];mesh=[];controlrows=[]
    with ThreadPoolExecutor(max_workers=8) as pool:data={x[0]['case_id']:x for x in pool.map(load_case,cases,buffersize=8)}
    lookup={(x['rod_radius_mm'],x['mesh_um'],x['scheme'],x['replicate']):x['case_id'] for x in cases}
    for case in cases:
        _,cfg,starts,outcomes=data[case['case_id']];counts=Counter(v['status'] for v in outcomes.values())
        table.append(dict(**{k:case[k] for k in ('case_id','rod_radius_mm','mesh_um','scheme','replicate')},points=256,voltage_V=cfg['voltage_V'],
            retained=counts['retained'],escaped=counts['escaped'],initial_exit=counts['initial_exit'],unresolved=sum(v for k,v in counts.items() if k not in KNOWN)))
        raw.extend(dict(case_id=case['case_id'],rod_radius_mm=case['rod_radius_mm'],mesh_um=case['mesh_um'],scheme=case['scheme'],
            id=int(s['id']),replicate=int(s['replicate']),seed=s['seed'],status=outcomes[int(s['id'])]['status'],exit_RF=outcomes[int(s['id'])]['first_exit_RF'],
            lab_x=s['lab_x'],lab_y=s['lab_y'],lab_vx_tau=s['lab_vx_tau'],lab_vy_tau=s['lab_vy_tau'],voltage_V=cfg['voltage_V'],
            field_sha256=cfg['field_sha256'],config_sha256=c.digest(cfg)) for s in starts)
    for rod in (.3,.6,1.5,1.9):
        for h in (50,35):
            differences=[];rescued=lost=0;unknown=0
            for rep in range(4):
                R=data[lookup[(rod,h,'R',rep)]][3];S=data[lookup[(rod,h,'S',rep)]][3]
                differences.append(100*(sum(x['status']=='retained' for x in R.values())-sum(x['status']=='retained' for x in S.values()))/256)
                for identifier in R:
                    known=R[identifier]['status'] in KNOWN and S[identifier]['status'] in KNOWN
                    rescue=known and R[identifier]['status']=='retained' and S[identifier]['status']!='retained'
                    loss=known and R[identifier]['status']!='retained' and S[identifier]['status']=='retained'
                    rescued+=rescue;lost+=loss;unknown+=not known
                    transitions.append(dict(rod_radius_mm=rod,mesh_um=h,replicate=rep,id=identifier,status_R=R[identifier]['status'],status_S=S[identifier]['status'],R_only=rescue,S_only=loss))
            mean,lo,hi=interval(differences)
            pairs.append(dict(rod_radius_mm=rod,mesh_um=h,points=1024,replicates=4,delta_R_minus_S_pp=mean,CI95_low_pp=lo,CI95_high_pp=hi,
                R_only=rescued,S_only=lost,unresolved_pairs=unknown,unresolved_lower_pp=mean-100*unknown/1024,unresolved_upper_pp=mean+100*unknown/1024))
        for scheme in 'RS':
            shifts=[];disagreements=0;unknown=0;exit_differences=[]
            for rep in range(4):
                one=data[lookup[(rod,50,scheme,rep)]][3];two=data[lookup[(rod,35,scheme,rep)]][3]
                shifts.append(100*(sum(x['status']=='retained' for x in two.values())-sum(x['status']=='retained' for x in one.values()))/256)
                disagreements+=sum(one[i]['status']!=two[i]['status'] for i in one)
                unknown+=sum(v['status'] not in KNOWN for v in list(one.values())+list(two.values()))
                exit_differences.extend(abs(one[i]['first_exit_RF']-two[i]['first_exit_RF']) for i in one if one[i]['first_exit_RF'] is not None and two[i]['first_exit_RF'] is not None)
            mesh.append(dict(rod_radius_mm=rod,scheme=scheme,points=1024,net_h35_minus_h50_pp=float(np.mean(shifts)),status_disagreements=disagreements,unresolved=unknown,
                max_exit_difference_RF=max(exit_differences,default=0.)))
    # Exact control profiles are separate from physical mesh differences.
    for rod in (.3,1.9):
        for scheme in 'RS':
            for profile in ('N48_cap64','N96_cap16'):
                shifts=[];mismatches=0;unknown=0
                for rep in range(4):
                    cid=lookup[(rod,35,scheme,rep)];one=data[cid][3]
                    two={i:c.read_json(e.OUT/f'RF_controls/{profile}/{cid}/outcomes/{i:04d}.json') for i in one}
                    shifts.append(100*(sum(x['status']=='retained' for x in two.values())-sum(x['status']=='retained' for x in one.values()))/256)
                    mismatches+=sum(one[i]['status']!=two[i]['status'] for i in one)
                    unknown+=sum(v['status'] not in KNOWN for v in two.values())
                controlrows.append(dict(rod_radius_mm=rod,mesh_um=35,scheme=scheme,profile=profile,points=1024,net_difference_pp=float(np.mean(shifts)),status_disagreements=mismatches,unresolved=unknown))
    for name,rows in [('RF_replicates',table),('RF_individual',raw),('paired_R_minus_S',pairs),('paired_ID_transitions',transitions),('mesh_RF',mesh),('cutoff_step_RF',controlrows)]:
        (OUT/f'{name}.csv').write_bytes(c.csv_data(rows))
    unknown=sum(x['unresolved'] for x in table)
    audit=dict(status='PASS_WITH_LIMITS' if unknown==0 and all(abs(x['net_h35_minus_h50_pp'])<=1 for x in mesh) and all(abs(x['net_difference_pp'])<=1 and not x['unresolved'] for x in controlrows) else 'REVIEW_REQUIRED',
        RF_outcomes=len(raw),new_RF_primary=c.read_json(r.OUT/'execution.json')['new_jobs'],RF_primary_reused=r.load()['reused'],
        new_RF_controls=c.read_json(e.OUT/'RF_controls/execution.json')['new_jobs'],unresolved=unknown,
        max_mesh_net_pp=max(abs(x['net_h35_minus_h50_pp']) for x in mesh),max_cutoff_step_net_pp=max(abs(x['net_difference_pp']) for x in controlrows),
        CI_scope='pointwise paired Student t over four independent scramble differences; no IID Bernoulli errors',
        source_sha256=c.sha(Path(__file__)))
    c.atomic_json(OUT/'RF_audit.json',audit);print(c.encode(audit).decode(),flush=True)


if __name__=='__main__':main()
