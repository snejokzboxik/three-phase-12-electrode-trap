"""Ideal two-helicity fields and leading micromotion launch maps for V5.

States use rho=r/R, velocity=d(rho)/d(tau), tau=Omega*t.  The map is a
leading approximation, not an exact Floquet transformation.  No RF integral
is performed here.  The existing production integrator remains unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np

from .dimensionless_dynamics_v12 import DimensionlessRFModel


def ideal_model(p, n, beta, g, *, phase_rad=0.):
    if isinstance(p,bool) or not isinstance(p,Integral) or p<2:
        raise ValueError("Require integer p>=2")
    if n is not None and (isinstance(n,bool) or not isinstance(n,Integral) or n<=p):
        raise ValueError("Require integer n>p, or n=None for beta=0")
    if not math.isfinite(beta) or beta<0 or (n is None and beta!=0):
        raise ValueError("Invalid higher-mode amplitude")
    if not math.isfinite(g) or g<0:
        raise ValueError("Require finite g>=0")
    # A pure leading field has no unused higher coefficients or n-dependent hash.
    order=p if beta==0 else n
    c,s=np.zeros(order+1,complex),np.zeros(order+1,complex)
    c[p],s[p]=1j/p,1/p
    if beta:
        c[n],s[n]=-1j*beta/n,beta/n
    return DimensionlessRFModel(c,s,float(g),phase_rad=phase_rad,
                                name=f"ideal_p{p}_n{n if beta else 'none'}_b{beta:g}")


def field_derivatives(model, xy, tau):
    """Unclipped prescribed polynomial: gradient, Hessian, d(gradient)/d(tau).

    The centre launch map queries the ideal analytic field. Production RF trial
    stages outside the aperture use the existing bounded extension in model.rhs;
    aperture events always use the actual unprojected particle coordinate.
    """
    xy=np.asarray(xy,dtype=float)
    if xy.shape!=(2,) or not np.all(np.isfinite(xy)) or not math.isfinite(tau):
        raise ValueError("Finite xy and tau required")
    z=complex(xy[0],xy[1])
    phase=math.remainder(tau+model.phase_rad,2*math.pi)
    co,si=math.cos(phase),math.sin(phase)
    coeff=model.cosine*co+model.sine*si
    timed=-model.cosine*si+model.sine*co
    first=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(coeff))
    second=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(coeff,2))
    first_t=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(timed))
    gradient=np.array([first.real,-first.imag])
    hessian=np.array([[second.real,-second.imag],[-second.imag,-second.real]])
    gradient_t=np.array([first_t.real,-first_t.imag])
    return gradient,hessian,gradient_t


def micromotion(model, xy, tau):
    """xi/R=-acceleration_RF, its spatial Jacobian, and its tau derivative."""
    gradient,hessian,gradient_t=field_derivatives(model,xy,tau)
    return model.coupling*gradient,model.coupling*hessian,model.coupling*gradient_t


def centre_to_lab(model, centre_state, tau, *, require_regular=True):
    state=np.asarray(centre_state,dtype=float)
    if state.shape!=(4,) or not np.all(np.isfinite(state)):
        raise ValueError("Finite four-component centre state required")
    xi,d_xi,xi_t=micromotion(model,state[:2],tau)
    jac=np.eye(2)+d_xi
    eigenvalues=np.linalg.eigvalsh(jac)
    condition=float(np.linalg.cond(jac))
    if require_regular and (eigenvalues[0]<=1e-10 or not math.isfinite(condition) or condition>1e8):
        raise ValueError("Nonregular leading micromotion position Jacobian")
    lab=np.r_[state[:2]+xi,jac@state[2:]+xi_t]
    return lab,dict(xi_norm=float(np.linalg.norm(xi)),d_xi_norm=float(np.linalg.norm(d_xi,2)),
                    jacobian_condition=condition,jacobian_min_eigenvalue=float(eigenvalues[0]),
                    initial_outside_aperture=bool(np.linalg.norm(lab[:2])>=model.aperture_rho))


@dataclass(frozen=True)
class InverseResult:
    status: str
    centre_state: np.ndarray | None
    iterations: int
    residual_position: float
    residual_velocity: float
    jacobian_condition: float
    message: str


def lab_to_centre(model, lab_state, tau, *, tolerance=2e-13, max_iterations=30):
    lab=np.asarray(lab_state,dtype=float)
    if lab.shape!=(4,) or not np.all(np.isfinite(lab)) or not math.isfinite(tau):
        raise ValueError("Finite four-component laboratory state required")
    if not math.isfinite(tolerance) or tolerance<=0 or max_iterations<1:
        raise ValueError("Invalid inverse iteration controls")
    x=lab[:2]-micromotion(model,lab[:2],tau)[0]
    residual=math.inf
    condition=math.inf
    message="iteration limit"
    for iteration in range(1,max_iterations+1):
        xi,d_xi,xi_t=micromotion(model,x,tau)
        jac=np.eye(2)+d_xi
        residual=float(np.linalg.norm(x+xi-lab[:2],ord=np.inf))
        condition=float(np.linalg.cond(jac))
        if np.linalg.eigvalsh(jac)[0]<=1e-10 or not math.isfinite(condition) or condition>1e8:
            message="nonregular or non-positive position Jacobian"
            break
        if residual<=tolerance:
            velocity=np.linalg.solve(jac,lab[2:]-xi_t)
            centre=np.r_[x,velocity]
            reconstructed,_=centre_to_lab(model,centre,tau)
            velocity_residual=float(np.max(abs(reconstructed[2:]-lab[2:])))
            return InverseResult("converged",centre,iteration,residual,velocity_residual,condition,"")
        step=np.linalg.solve(jac,x+xi-lab[:2])
        accepted=False
        for power in range(16):
            trial=x-step/(2**power)
            if not np.all(np.isfinite(trial)) or np.linalg.norm(trial)>4:
                continue
            trial_res=np.linalg.norm(trial+micromotion(model,trial,tau)[0]-lab[:2],ord=np.inf)
            if trial_res<residual:
                x=trial
                accepted=True
                break
        if not accepted:
            message="line search did not reduce position residual"
            break
    return InverseResult("unresolved",None,iteration,residual,math.inf,condition,message)


def polar_reference_acceleration(p,n,beta,g,xy,tau,phase_rad=0.):
    """Independent trigonometric reference, including rho=0 and absent n."""
    x,y=map(float,xy)
    rho,theta=math.hypot(x,y),math.atan2(y,x)
    chi=tau+phase_rad
    angle=(p-1)*theta-chi+math.pi/2
    dx=rho**(p-1)*math.cos(angle)
    dy=rho**(p-1)*math.sin(angle)
    if beta:
        angle=(n-1)*theta+chi-math.pi/2
        dx+=beta*rho**(n-1)*math.cos(angle)
        dy+=beta*rho**(n-1)*math.sin(angle)
    return np.array([-g*dx,g*dy])


def global_map_deformation_bound(p,n,beta,g,radius=1.):
    """Upper bound on ||D xi|| over a disk, all RF phases; <1 implies injectivity."""
    value=g*(p-1)*radius**(p-2)
    if beta:
        value+=g*beta*(n-1)*radius**(n-2)
    return float(value)
