"""Defined local averaging indicators on a model-stratified slow-path subset."""
from pathlib import Path
import math
import numpy as np
from scipy.integrate import solve_ivp
import averaged_synthetic as a
import run_synthetic as d
c=d.c
OUT=d.OUT/'path_diagnostics'


def main():
    selected=[];rows=[]
    for case in a.active_cases():
        i=case['identity'];f=i['field'];par=i['params']
        if case['replicate']!=0 or i['launch_protocol']!='fixed_centre' or i['phase_rad']!=0 or par['eta']!=1 or par['g_scale'] not in (1,2) or f['beta'] not in (0.,.65892,1.):continue
        _,_,starts=d.case_data(case)
        choices={int(min(starts,key=lambda s:float(s['margin_Estar']))['id']):'min initial margin',
                 int(max(starts,key=lambda s:float(s['centre_x'])**2+float(s['centre_y'])**2)['id']):'max initial radius'}
        for identifier,reason in choices.items():
            s=next(s for s in starts if int(s['id'])==identifier)
            p=f['p'];n=f['n'] or p+1;b=f['beta'];g=par['g']
            y=np.array([float(s[k]) for k in ('centre_x','centre_y','centre_vx_tau','centre_vy_tau')]);y[2:]/=g
            primary=c.read_json(a.OUT/'primary'/a.key(case)/f'outcomes/{identifier:04d}.json')
            horizon=primary['m3_exit_RF'] if primary['m3_exit_RF'] is not None else 1000.
            duration=g*2*math.pi*horizon
            def rhs(t,z):
                r2=z[0]**2+z[1]**2
                return np.r_[z[2:],-((p-1)*r2**(p-2)+(n-1)*b*b*r2**(n-2))*z[:2]]
            sol=solve_ivp(rhs,(0.,duration),y,method='DOP853',rtol=2e-12,atol=2e-14,max_step=.05,dense_output=True)
            clocks=np.linspace(0.,duration,max(2,int(math.ceil(duration/.025))+1));states=sol.sol(clocks)
            z=states[0]+1j*states[1];r=abs(z);angle=clocks/g
            cp=np.sin(angle)+1j*np.cos(angle);cn=b*(np.sin(angle)-1j*np.cos(angle))
            grad=cp*z**(p-1)+cn*z**(n-1)
            hess=(p-1)*cp*z**(p-2)+(n-1)*cn*z**(n-2)
            q=r**(p-1)+b*r**(n-1);H=(p-1)*r**(p-2)+b*(n-1)*r**(n-2)
            speed=np.linalg.norm(states[2:],axis=0)
            variation=np.divide(2*math.pi*g*abs(hess)*speed,q,out=np.zeros_like(q),where=q>1e-14)
            variation_bound=np.divide(2*math.pi*g*H*speed,q,out=np.zeros_like(q),where=q>1e-14)
            selected.append(dict(case_id=case['case_id'],id=identifier,selection=reason))
            rows.append(dict(case_id=case['case_id'],id=identifier,p=p,n=f['n'],beta=b,g_scale=par['g_scale'],
                horizon_RF=horizon,samples=len(clocks),scipy_success=sol.success,max_radius_R=float(r.max()),
                sampled_max_xi_R=float((g*abs(grad)).max()),sampled_max_Dxi_norm=float((g*abs(hess)).max()),
                phase_envelope_xi_R_max_on_samples=float((g*q).max()),phase_envelope_Dxi_max_on_samples=float((g*H).max()),
                sampled_local_relative_force_variation=float(variation.max()),
                phase_envelope_local_relative_force_variation_max_on_samples=float(variation_bound.max())))
    OUT.mkdir(parents=True,exist_ok=True)
    d.frozen(OUT/'selection.json',c.encode(selected));(OUT/'indicators.csv').write_bytes(c.csv_data(rows))
    audit=dict(status='PASS' if all(r['scipy_success'] for r in rows) else 'REVIEW_REQUIRED',trajectories=len(rows),
        source_sha256=c.sha(Path(__file__)),sample_max_slow_spacing=.025,
        definitions=dict(xi='g*|grad f(X,tau)|',Dxi='g*||Hess f||_2',
            relative_force_variation='2*pi*g*||Hess f||_2*|u| / [rho^(p-1)+beta*rho^(n-1)]; first-order local change along slow motion per RF period',
            phase_envelopes='replace gradient/Hessian norms by sum of mode amplitudes at each sampled radius'),
        interpretation='sampled diagnostics and phase envelopes at those samples, not proven stability thresholds or certified whole-path maxima',
        maximum_sampled_Dxi=max(r['sampled_max_Dxi_norm'] for r in rows),maximum_sampled_xi_R=max(r['sampled_max_xi_R'] for r in rows))
    c.atomic_json(OUT/'audit.json',audit);print(c.encode(audit).decode())


if __name__=='__main__':main()
