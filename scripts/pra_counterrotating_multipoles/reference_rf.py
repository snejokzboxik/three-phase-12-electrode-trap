"""Independent SciPy DOP853 check with power-polynomial first-exit roots.

This diagnostic uses polynomial roots/critical points instead of the production
Bernstein subdivision. It is floating-point validation, not interval certification.
"""
import math
import numpy as np
from numpy.polynomial import Polynomial
from scipy.integrate import DOP853


def first_dense_exit(dense, radius=1.):
    old=np.asarray(dense.y_old)
    # Each DOP853 dense basis product is bounded by 1 on [0,1].
    if np.linalg.norm(old[:2])+np.linalg.norm(dense.F[:,:2],axis=1).sum()<radius-1e-13:
        return None
    x=Polynomial([0.,1.])
    polys=[Polynomial([0.]),Polynomial([0.])]
    for i,f in enumerate(reversed(dense.F)):
        for j in range(2):
            polys[j]=(polys[j]+float(f[j]))*(x if i%2==0 else 1-x)
    for j in range(2):
        polys[j]+=float(old[j])
    curve=polys[0]*polys[0]+polys[1]*polys[1]-radius*radius
    roots=sorted(float(r.real) for r in curve.roots() if abs(r.imag)<1e-8 and -1e-12<=r.real<=1+1e-12)
    derivative=curve.deriv()
    for root in roots:
        root=float(np.clip(root,0.,1.))
        if abs(curve(root))<1e-9 and derivative(root)>1e-12:
            return dense.t_old+dense.h*root
    critical=[0.,1.]+[float(r.real) for r in derivative.roots() if abs(r.imag)<1e-8 and 0<r.real<1]
    if max(curve(c) for c in critical)>1e-12:
        raise RuntimeError("Unresolved independent dense-polynomial crossing")
    return None


def reference_segment(model, initial, start_RF, end_RF, *, rhs=None, max_step_RF=1/16,
                      rtol=2e-10, atol=2e-12):
    state=np.asarray(initial,float)
    if np.linalg.norm(state[:2])>=model.aperture_rho:
        return dict(status="initial_exit",first_exit_RF=start_RF,final_state=state.tolist(),steps=0,hidden_exit=False)
    solver=DOP853(rhs if rhs is not None else model.rhs,2*math.pi*start_RF,state,2*math.pi*end_RF,
                  max_step=2*math.pi*max_step_RF,rtol=rtol,atol=atol)
    steps=0
    while solver.status=="running":
        solver.step()
        if solver.status=="failed":
            return dict(status="numerical_error",first_exit_RF=None,final_state=solver.y.tolist(),steps=steps,hidden_exit=False)
        steps+=1
        dense=solver.dense_output()
        event=first_dense_exit(dense,model.aperture_rho)
        if event is not None:
            return dict(status="escaped",first_exit_RF=event/(2*math.pi),final_state=dense(event).tolist(),steps=steps,
                        hidden_exit=bool(np.linalg.norm(solver.y[:2])<model.aperture_rho))
    return dict(status="retained",first_exit_RF=None,final_state=solver.y.tolist(),steps=steps,hidden_exit=False)
