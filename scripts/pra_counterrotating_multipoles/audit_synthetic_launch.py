"""All-ID launch Jacobians and forward/inverse residual audit, without new RF."""
from pathlib import Path
import math
import numpy as np
import averaged_synthetic as a
import run_synthetic as d
c=d.c


def main():
    rows=[]
    for case in a.active_cases():
        cfg,_,starts=d.case_data(case);m=cfg['mode'];p=m['p'];n=m['n'] or p+1;b=m['beta'];g=m['g'];phase=m['phase_rad']
        X=np.array([[float(s[k]) for k in ('centre_x','centre_y','centre_vx_tau','centre_vy_tau')] for s in starts])
        lab=np.array([[float(s[k]) for k in ('lab_x','lab_y','lab_vx_tau','lab_vy_tau')] for s in starts])
        z=X[:,0]+1j*X[:,1]
        cp=complex(math.sin(phase),math.cos(phase));cn=b*complex(math.sin(phase),-math.cos(phase))
        grad=cp*z**(p-1)+cn*z**(n-1)
        H=(p-1)*cp*z**(p-2)+(n-1)*cn*z**(n-2)
        dt=complex(math.cos(phase),-math.sin(phase))*z**(p-1)+b*complex(math.cos(phase),math.sin(phase))*z**(n-1)
        reconstructed=X.copy()
        reconstructed[:,0]+=g*grad.real;reconstructed[:,1]-=g*grad.imag
        reconstructed[:,2]+=g*(H.real*X[:,2]-H.imag*X[:,3]+dt.real)
        reconstructed[:,3]+=g*(-H.imag*X[:,2]-H.real*X[:,3]-dt.imag)
        residual=np.max(abs(reconstructed-lab),axis=1);deformation=g*abs(H)
        bound=g*((p-1)+b*(n-1))
        for j,s in enumerate(starts):
            rows.append(dict(case_id=case['case_id'],id=int(s['id']),replicate=case['replicate'],
                xi_norm_R=float(g*abs(grad[j])),Dxi_norm=float(deformation[j]),
                jacobian_min_eigenvalue=float(1-deformation[j]),jacobian_condition=float((1+deformation[j])/(1-deformation[j])),
                global_unit_disk_deformation_bound=bound,forward_state_residual=float(residual[j]),
                inverse_position_residual=float(s['inverse_position_residual']),inverse_velocity_residual=float(s['inverse_velocity_residual']),
                initial_lab_exit=bool(np.linalg.norm(lab[j,:2])>=1),
                centre_in_unit_disk=bool(np.linalg.norm(X[j,:2])<=1)))
    out=d.OUT/'launch';out.mkdir(parents=True,exist_ok=True)
    (out/'diagnostics.csv').write_bytes(c.csv_data(rows))
    audit=dict(status='PASS' if all(r['centre_in_unit_disk'] and r['global_unit_disk_deformation_bound']<1 and r['jacobian_min_eigenvalue']>0 and r['forward_state_residual']<1e-10 and r['inverse_position_residual']<1e-10 and r['inverse_velocity_residual']<1e-10 for r in rows) else 'REVIEW_REQUIRED',
        points=len(rows),max_Dxi=max(r['Dxi_norm'] for r in rows),max_xi_R=max(r['xi_norm_R'] for r in rows),
        max_jacobian_condition=max(r['jacobian_condition'] for r in rows),
        max_global_unit_disk_deformation_bound=max(r['global_unit_disk_deformation_bound'] for r in rows),
        max_forward_state_residual=max(r['forward_state_residual'] for r in rows),
        max_inverse_position_residual=max(r['inverse_position_residual'] for r in rows),
        max_inverse_velocity_residual=max(r['inverse_velocity_residual'] for r in rows),
        initial_lab_exits=sum(r['initial_lab_exit'] for r in rows),source_sha256=c.sha(Path(__file__)),
        interpretation='harmonic Hessian eigenvalues +/-|f_second|; global deformation <1 implies injective initial position map on unit disk; no RF fate follows')
    c.atomic_json(out/'audit.json',audit);print(c.encode(audit).decode())


if __name__=='__main__':main()
