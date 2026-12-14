"""One further native profile, triggered by an actual base/tight fate change."""
from pathlib import Path
import run_geometry_native as n
c=n.c;e=n.e
OUT=e.OUT/'native_refinement'
PROFILE=dict(steps=200,rtol=2e-12,atol=[2e-16,2e-16,2e-14,2e-14])


def main():
    compared=c.read_csv(e.OUT/'native_analysis/tight_comparisons.csv')
    design=c.read_json(e.OUT/'native_analysis/tight_design.json');reg=c.read_json(e.OUT/'native/registry.json')
    flagged=[r for r in compared if r['status_disagreement']=='True'];jobs=[]
    for row in flagged:
        parent=next(x for x in design['jobs'] if x['job_id']==row['tight_job_id'])
        physical=dict(parent['physical'],solver=PROFILE)
        jobs.append(dict(parent,job_id=c.digest(physical),physical=physical,reuse=None,parent_tight_job_id=parent['job_id']))
    frozen=dict(trigger='every observed base/tight native status change, one further profile; not a population selection',
        jobs=jobs,profile=PROFILE,source_sha256=c.sha(Path(__file__)))
    e.frozen(OUT/'design.json',frozen)
    n.OUT=OUT;n.SOLVER=PROFILE;rows=[]
    for job in jobs:
        result=n.run_job(job,reg['protocol'])
        parent=next(x for x in compared if x['tight_job_id']==job['parent_tight_job_id'])
        rows.append(dict(job_id=job['job_id'],parent_tight_job_id=job['parent_tight_job_id'],status=result['status'],
            exit_RF=result['escape_RF'],tight_status=parent['tight_status'],tight_exit_RF=parent['tight_exit_RF'],
            status_disagreement=result['status']!=parent['tight_status'],
            exit_difference_RF=abs(result['escape_RF']-float(parent['tight_exit_RF'])) if result['escape_RF'] is not None and parent['tight_exit_RF'] else None,
            interpretation='profile-sensitive ID; primary and tight results preserved; no all-trajectory convergence claim'))
        print(c.encode(rows[-1]).decode(),flush=True)
    (OUT/'comparisons.csv').write_bytes(c.csv_data(rows))
    c.atomic_json(OUT/'audit.json',dict(status='COMPLETE_WITH_PROFILE_SENSITIVITY',profiles=len(rows),unresolved_numerical_errors=sum(r['status']=='numerical_error' for r in rows),
        tightened_status_disagreements=sum(r['status_disagreement'] for r in rows),
        max_tightened_exit_difference_RF=max((r['exit_difference_RF'] or 0.) for r in rows),
        interpretation='Original coarse native fate is not converged; later profiles diagnose sensitivity without proving a unique exact exit time'))


if __name__=='__main__':main()
