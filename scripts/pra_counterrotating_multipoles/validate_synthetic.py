"""Stage D controls: all-ID M3 half step and independent radial quadrature."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import math
from pathlib import Path
import time
import numpy as np
from scipy.integrate import quad,solve_ivp
from scipy.optimize import brentq
import averaged_synthetic as a
import run_synthetic as d
c=d.c
OUT=d.OUT / 'average_controls'


def radial_time(m,start):
    xy=np.array([float(start['centre_x']),float(start['centre_y'])]);u=np.array([float(start['centre_vx_tau']),float(start['centre_vy_tau'])])/m['g']
    r=float(np.linalg.norm(xy));p=m['p'];n=m['n'] or p+1;b=m['beta']
    W=lambda s:s**(2*p-2)+b*b*s**(2*n-2)
    E=float(u@u)+W(r);j=float(xy[0]*u[1]-xy[1]*u[0]);ur=float(xy@u)/r
    F=lambda s:E-W(s)-j*j/(s*s)
    if ur>=0:
        value,error=quad(lambda s:1/math.sqrt(max(F(s),1e-300)),r,1.,epsabs=1e-10,epsrel=1e-10)
    else:
        lower=brentq(F,max(1e-14,abs(j)/math.sqrt(E)*.5),r,xtol=5e-15)
        derivative=-(2*p-2)*lower**(2*p-3)-b*b*(2*n-2)*lower**(2*n-3)+2*j*j/lower**3
        def part(upper):
            delta=upper-lower
            def f(s):
                z=lower+delta*s*s
                if s<1e-5:return 2*math.sqrt(delta/derivative)
                return 2*delta*s/math.sqrt(max(F(z),1e-300))
            return quad(f,0.,1.,epsabs=2e-9,epsrel=2e-9)
        one,e1=part(r);two,e2=part(1.);value=one+two;error=e1+e2
    return value/m['g']/2/math.pi,error/m['g']/2/math.pi


def independent_reference(m,start,primary):
    y=np.array([float(start[k]) for k in ('centre_x','centre_y','centre_vx_tau','centre_vy_tau')]);y[2:]/=m['g']
    p=m['p'];n=m['n'] or p+1;b=m['beta'];g=m['g']
    target=max([v for v in (primary['centre_exit_RF'],primary['m3_exit_RF'],10.) if v is not None])+.125
    target=min(1000.,target)
    def rhs(s,z):
        r2=z[0]**2+z[1]**2
        return np.r_[z[2:],-((p-1)*r2**(p-2)+(n-1)*b*b*r2**(n-2))*z[:2]]
    solution=solve_ivp(rhs,(0.,g*2*math.pi*target),y,method='DOP853',rtol=2e-13,atol=2e-15,max_step=.01,dense_output=True)
    model=c.ideal_model(p,m['n'],b,g,phase_rad=m['phase_rad'])
    def laboratory(rf):
        z=solution.sol(g*2*math.pi*rf)
        return np.linalg.norm(c.centre_to_lab(model,np.r_[z[:2],g*z[2:]],2*math.pi*rf,require_regular=False)[0][:2])-1.
    # Independent phase grid with two refinements; a diagnostic, not the
    # production event algorithm or a proof excluding arbitrarily thin grazes.
    exits=[]
    for cap in (64,128):
        grid=np.linspace(0,target,int(math.ceil(target*cap))+1)
        previous=laboratory(0.);root=0. if previous>=0 else None
        if root is None:
            for left,right in zip(grid[:-1],grid[1:]):
                current=laboratory(right)
                if previous<=0<current:
                    root=brentq(laboratory,left,right,xtol=2e-12);break
                previous=current
        exits.append(root)
    return dict(reference_horizon_RF=target,scipy_success=solution.success,
                m3_exit_cap64=exits[0],m3_exit_cap128=exits[1],
                M3_primary_exit_RF=primary['m3_exit_RF'],
                exit_difference_RF=abs(exits[1]-primary['m3_exit_RF']) if exits[1] is not None and primary['m3_exit_RF'] is not None else None,
                phase_refinements_agree=(exits[0] is None and exits[1] is None) or (exits[0] is not None and exits[1] is not None and abs(exits[0]-exits[1])<1e-8))


def main():
    a.build();a.library();cases=a.active_cases();jobs=[]
    for case in cases:
        cfg=dict(a.config(case),max_slow_step=.125)
        _,_,starts=d.case_data(case)
        d.frozen(a.OUT/'half_step'/a.key(case)/'config.json',c.encode(cfg))
        for start in starts:
            path=a.OUT/'half_step'/a.key(case)/f"outcomes/{int(start['id']):04d}.json"
            if not path.exists():jobs.append((case,cfg,start,'half_step'))
    began=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(a.job,*job) for job in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%4096==0 or count==len(jobs):
                progress=dict(finished_new=count,scheduled=len(jobs),wall_seconds=time.perf_counter()-began)
                c.atomic_json(OUT/'progress.json',progress);print(c.encode(progress).decode(),flush=True)
    comparison=[];disagreements=[];refs=[];quadrows=[];selected=[]
    def read_panel(case):
        _,_,starts=d.case_data(case);key=a.key(case);records={}
        for start in starts:
            identifier=int(start['id']);name=f'outcomes/{identifier:04d}.json'
            records[identifier]=(c.read_json(a.OUT/'primary'/key/name),c.read_json(a.OUT/'half_step'/key/name))
        return case,starts,records
    reader=ThreadPoolExecutor(max_workers=8)
    for case,starts,records in reader.map(read_panel,cases,buffersize=8):
        cfg=a.config(case);m=cfg['mode'];counts=Counter();maximum=0.
        primary={}
        for start in starts:
            identifier=int(start['id']);name=f'outcomes/{identifier:04d}.json'
            one,two=records[identifier]
            primary[identifier]=one
            for label in ('centre','m3'):
                counts[f'{label}_disagreements']+=one[f'{label}_status']!=two[f'{label}_status']
                counts[f'{label}_retention_shift']+=(two[f'{label}_status']=='retained')-(one[f'{label}_status']=='retained')
                counts[f'{label}_unresolved']+=two[f'{label}_status'] not in {'retained','escaped','initial_exit'}
                if one[f'{label}_exit_RF'] is not None and two[f'{label}_exit_RF'] is not None:
                    maximum=max(maximum,abs(one[f'{label}_exit_RF']-two[f'{label}_exit_RF']))
            if one['m3_status']!=two['m3_status'] or one['centre_status']!=two['centre_status']:
                disagreements.append(dict(case_id=case['case_id'],id=identifier,centre_primary=one['centre_status'],centre_half=two['centre_status'],
                    m3_primary=one['m3_status'],m3_half=two['m3_status']))
        comparison.append(dict(case_id=case['case_id'],points=256,max_exit_difference_RF=maximum,
                              **{k:counts[k] for k in ('centre_disagreements','m3_disagreements','centre_retention_shift','m3_retention_shift','centre_unresolved','m3_unresolved')}))
        # A fixed, model-stratified diagnostic subset, all rep0.
        i=case['identity'];f=i['field'];par=i['params']
        if case['replicate']==0 and i['launch_protocol']=='fixed_centre' and par['eta']==1 and par['g_scale'] in (1,2) and f['beta'] in (0.,.65892) and f['p'] in (2,4,6) and i['phase_rad']==0:
            accessible=[s for s in starts if s['margin_Estar']!='' and float(s['margin_Estar'])< -1e-10]
            if accessible:
                chosen=min(accessible,key=lambda s:float(s['margin_Estar']))
                selected.append(dict(case_id=case['case_id'],id=int(chosen['id']),selection='most negative initial margin in fixed model stratum'))
                expected,error=radial_time(m,chosen);actual=primary[int(chosen['id'])]['centre_exit_RF']
                quadrows.append(dict(case_id=case['case_id'],id=int(chosen['id']),quadrature_exit_RF=expected,quadrature_error_RF=error,
                                     centre_exit_RF=actual,absolute_difference_RF=abs(expected-actual) if actual is not None else None))
                path=OUT/f"independent/{case['case_id']}_{int(chosen['id']):04d}.json"
                if path.exists():ref=c.read_json(path)
                else:
                    ref=independent_reference(m,chosen,primary[int(chosen['id'])]);c.atomic_json(path,ref)
                refs.append(dict(case_id=case['case_id'],id=int(chosen['id']),**ref))
    reader.shutdown()
    OUT.mkdir(parents=True,exist_ok=True)
    for name,rows in [('half_step_cases',comparison),('half_step_disagreement_IDs',disagreements),('radial_quadrature',quadrows),('independent_M3',refs)]:
        if rows:(OUT/f'{name}.csv').write_bytes(c.csv_data(rows))
    d.frozen(OUT/'independent_selection.json',c.encode(selected))
    audit=dict(status='PASS' if not disagreements and all(r['centre_unresolved']==r['m3_unresolved']==0 for r in comparison)
               and all(r['absolute_difference_RF'] is not None and r['absolute_difference_RF']<2e-6 for r in quadrows)
               and all(r['phase_refinements_agree'] and (r['exit_difference_RF'] is None or r['exit_difference_RF']<2e-6) for r in refs) else 'REVIEW_REQUIRED',
        half_step_outcomes=len(cases)*256,status_disagreements=len(disagreements),
        max_exit_difference_RF=max(r['max_exit_difference_RF'] for r in comparison),
        independent_M3_references=len(refs),radial_quadratures=len(quadrows),
        max_radial_time_difference_RF=max(r['absolute_difference_RF'] or 0 for r in quadrows),
        max_independent_M3_difference_RF=max(r['exit_difference_RF'] or 0 for r in refs),
        source_sha256=c.sha(Path(__file__)),new_half_step_jobs=len(jobs),wall_seconds=time.perf_counter()-began)
    c.atomic_json(OUT/'audit.json',audit);print(c.encode(audit).decode(),flush=True)


if __name__=='__main__':main()
