"""Stage E native disagreements, prespecified tight-profile selection and audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import math
from pathlib import Path
import time
import numpy as np
import run_geometry_native as n
import run_geometry_rf as r
c=n.c;e=n.e
OUT=e.OUT/'native_analysis'
TIGHT=dict(steps=100,rtol=2e-11,atol=[2e-15,2e-15,2e-13,2e-13])


def native_result(job):
    if job['reuse']:
        value=job['reuse']
        if c.sha(e.ROOT/value['path'])!=value['sha256']:raise RuntimeError('Reused native outcome changed')
        return value
    result=c.read_json(n.OUT/'cases'/job['job_id']/'result.json')
    if result['physical_sha256']!=c.digest(job['physical']):raise RuntimeError('Native physical profile differs')
    return result


def compare():
    registry=c.read_json(n.OUT/'registry.json');rf=r.load()['cases'];rows=[];selected=[];c.library()
    for job in registry['jobs']:
        p=job['physical'];v=native_result(job);identifier=p['id'];rod=p['rod_radius_mm'];h=p['mesh_um'];scheme=p['scheme']
        if identifier<1024:
            case=next(x for x in rf if x['rod_radius_mm']==rod and x['mesh_um']==h and x['scheme']==scheme and x['replicate']==identifier//256)
            reference=r.outcome(case,identifier)
        else:
            path=OUT/f'additional_N48/{scheme}_{identifier}_h{h}.json'
            if path.exists():reference=c.read_json(path)
            else:
                protocol=registry['protocol'];omega=2*math.pi*protocol['frequency_Hz'];state=np.array(p['initial_state_SI'])/[.008,.008,.008*omega,.008*omega]
                m,_=r.model(rod,h,scheme)
                result,stats=c.compiled_segment(m,state,0.,1000.,max_step_rf=1/16,rtol=2e-10,atol=2e-12,samples_per_rf=1)
                reference=dict(status=result.status,first_exit_RF=result.escape_period,final_state=result.final_state.tolist(),reached_RF=result.reached_period)
                c.atomic_json(path,reference)
        row=dict(job_id=job['job_id'],rod_radius_mm=rod,mesh_um=h,scheme=scheme,id=identifier,replicate=p['replicate'],selection=job['selection'],
            native_status=v['status'],native_exit_RF=v['escape_RF'],native_reached_RF=v['reached_RF'],N48_status=reference['status'],N48_exit_RF=reference['first_exit_RF'],
            status_disagreement=v['status']!=reference['status'],
            exit_difference_RF=abs(v['escape_RF']-reference['first_exit_RF']) if v['escape_RF'] is not None and reference['first_exit_RF'] is not None else None,
            native_reused=job['reuse'] is not None,max_zero_time_run=v.get('max_zero_time_run',None),
            error=v.get('error'))
        rows.append(row)
    byid={(r['rod_radius_mm'],r['scheme'],r['id'],r['mesh_um']):r for r in rows}
    for row in rows:
        other=byid[(row['rod_radius_mm'],row['scheme'],row['id'],85-row['mesh_um'])]
        row['mesh_status_disagreement']=row['native_status']!=other['native_status']
        row['mesh_exit_difference_RF']=abs(row['native_exit_RF']-other['native_exit_RF']) if row['native_exit_RF'] is not None and other['native_exit_RF'] is not None else None
    # This is diagnostic refinement, not a population selection or a claim
    # that agreement at a single tighter profile proves trajectory convergence.
    candidates=[x for x in rows if x['selection']=='previously_disputed' or x['status_disagreement'] or x['mesh_status_disagreement'] or x['native_status']=='numerical_error']
    candidates.sort(key=lambda x:(x['selection']!='previously_disputed',x['native_status']!='numerical_error',not x['mesh_status_disagreement'],x['rod_radius_mm'],x['scheme'],x['id'],x['mesh_um']))
    for row in candidates[:12]:
        old=next(x for x in registry['jobs'] if x['job_id']==row['job_id'])
        p=dict(old['physical'],solver=TIGHT);selected.append(dict(old,job_id=c.digest(p),physical=p,reuse=None,parent_job_id=old['job_id']))
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'native_vs_N48.csv').write_bytes(c.csv_data(rows))
    design=dict(rule='all disputed IDs, then unknown/mesh or N48 fate disagreements, up to 12 mesh-ID diagnostic profiles',
        candidate_profiles=len(candidates),jobs=selected,solver=TIGHT,source_sha256=c.sha(Path(__file__)))
    e.frozen(OUT/'tight_design.json',design)
    print(c.encode(dict(native_outcomes=len(rows),N48_status_disagreements=sum(x['status_disagreement'] for x in rows),mesh_status_disagreements=sum(x['mesh_status_disagreement'] for x in rows),
                        unresolved=sum(x['native_status']=='numerical_error' for x in rows),tight_profiles=len(selected),candidate_profiles=len(candidates))).decode())


def tight_worker(job,protocol):
    # Explicit profile/output arguments for the unchanged native checkpoint
    # routine; the serialized physical solver and actual solver agree.
    n.OUT=e.OUT/'native_tight';n.SOLVER=job['physical']['solver']
    return n.run_job(job,protocol)


def run_tight():
    design=c.read_json(OUT/'tight_design.json');reg=c.read_json(n.OUT/'registry.json')
    if design['source_sha256']!=c.sha(Path(__file__)):raise RuntimeError('Tight-control source changed')
    began=time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(tight_worker,j,reg['protocol']) for j in design['jobs']]
        for count,future in enumerate(as_completed(futures),1):
            result=future.result();progress=dict(finished=count,total=len(futures),status=result['status'],wall_seconds=time.perf_counter()-began)
            c.atomic_json(OUT/'tight_progress.json',progress);print(c.encode(progress).decode(),flush=True)
    c.atomic_json(OUT/'tight_execution.json',dict(profiles=len(design['jobs']),wall_seconds=time.perf_counter()-began,workers=4))


def audit():
    rows=c.read_csv(OUT/'native_vs_N48.csv');design=c.read_json(OUT/'tight_design.json');comparisons=[]
    for job in design['jobs']:
        parent=next(x for x in rows if x['job_id']==job['parent_job_id']);result=c.read_json(e.OUT/'native_tight/cases'/job['job_id']/'result.json')
        comparisons.append(dict(parent_job_id=job['parent_job_id'],tight_job_id=job['job_id'],rod_radius_mm=parent['rod_radius_mm'],mesh_um=parent['mesh_um'],scheme=parent['scheme'],id=parent['id'],
            base_status=parent['native_status'],tight_status=result['status'],base_exit_RF=parent['native_exit_RF'],tight_exit_RF=result['escape_RF'],
            status_disagreement=parent['native_status']!=result['status'],
            exit_difference_RF=abs(float(parent['native_exit_RF'])-result['escape_RF']) if parent['native_exit_RF'] and result['escape_RF'] is not None else None,
            error=result.get('error')))
    (OUT/'tight_comparisons.csv').write_bytes(c.csv_data(comparisons))
    unknown=sum(x['native_status']=='numerical_error' for x in rows)+sum(x['tight_status']=='numerical_error' for x in comparisons)
    # Native disagreement restricts interpretation; it does not rewrite a
    # production N48 outcome or the field/barrier convergence result.
    result=dict(status='COMPLETE_WITH_NATIVE_LIMITS' if unknown==0 else 'COMPLETE_WITH_UNRESOLVED_NATIVE',
        selected_IDs=26,native_outcomes=52,new_native=48,reused_native=4,additional_N48_references=len(list((OUT/'additional_N48').glob('*.json'))),
        native_vs_N48_status_disagreements=sum(x['status_disagreement']=='True' for x in rows),
        native_mesh_status_disagreements=sum(x['mesh_status_disagreement']=='True' for x in rows),
        native_mesh_discordant_IDs=sum(x['mesh_status_disagreement']=='True' for x in rows)//2,
        tight_profiles=len(comparisons),tight_status_disagreements=sum(x['status_disagreement'] for x in comparisons),
        max_same_mesh_tight_exit_difference_RF=max((x['exit_difference_RF'] or 0.) for x in comparisons),
        unresolved=unknown,source_sha256=c.sha(Path(__file__)),
        interpretation='26 outcome-enriched IDs; no population fraction; individual long-time fate/exit can depend on field and mesh; primary claim limited to full-complex N48',
        all_native_horizons_RF=1000)
    c.atomic_json(OUT/'audit.json',result);print(c.encode(result).decode())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--compare',action='store_true');p.add_argument('--tight',action='store_true');p.add_argument('--audit',action='store_true');args=p.parse_args()
    if args.compare:compare()
    if args.tight:run_tight()
    if args.audit:audit()
