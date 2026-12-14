"""Leading-averaged centre acceptance. These functions do not predict lab RF first exit.

Energy is in E*=m*Omega**2*R**2*g**2/2; centre velocity u=V/(Omega*R*g).
The angular integral is exact; only the radial integral is quadrature.
"""
from __future__ import annotations

from functools import lru_cache
import math
from numbers import Integral

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import brentq


def validate(p, n, beta):
    if isinstance(p,bool) or isinstance(n,bool) or not isinstance(p,Integral) or not isinstance(n,Integral) or not 2<=p<n:
        raise ValueError("Orders must be integers n>p>=2")
    if not math.isfinite(beta) or beta<0:
        raise ValueError("beta must be finite and nonnegative")


def _one_minus_power(s, power):
    s=np.asarray(s,dtype=float)
    with np.errstate(divide="ignore"):
        return -np.expm1(power*np.log(s))


def radial_margin(p, n, beta, rho):
    """D(rho)=W(1)-W(rho); no division by rho, including the origin."""
    validate(p,n,beta)
    rho=np.asarray(rho,dtype=float)
    if not np.all(np.isfinite(rho)) or np.any((rho<0)|(rho>1)):
        raise ValueError("rho must lie in [0,1]")
    return _one_minus_power(rho*rho,p-1)+beta*beta*_one_minus_power(rho*rho,n-1)


def potential(p, n, beta, rho):
    validate(p,n,beta)
    rho=np.asarray(rho,dtype=float)
    return rho**(2*(p-1))+beta*beta*rho**(2*(n-1))


def energy_margin(p, n, beta, xy, u):
    """(V_L(R)-H)/E*=D-|u|^2+(x*u_y-y*u_x)^2, including r=0."""
    xy,u=np.asarray(xy,dtype=float),np.asarray(u,dtype=float)
    if xy.shape!=u.shape or xy.shape[-1:]!=(2,) or not np.all(np.isfinite(xy)) or not np.all(np.isfinite(u)):
        raise ValueError("Finite xy and u arrays with matching (...,2) shape required")
    rho=np.linalg.norm(xy,axis=-1)
    angular=xy[...,0]*u[...,1]-xy[...,1]*u[...,0]
    return radial_margin(p,n,beta,rho)-np.sum(u*u,axis=-1)+angular*angular


def classify_margin(margin, tolerance=1e-10):
    """+1 strict blocked; -1 energetically accessible; 0 boundary band, not an RF status."""
    if not math.isfinite(tolerance) or tolerance<0:
        raise ValueError("Invalid boundary-band tolerance")
    margin=np.asarray(margin,dtype=float)
    if not np.all(np.isfinite(margin)):
        raise ValueError("Nonfinite margin")
    return np.where(margin>tolerance,1,np.where(margin < -tolerance,-1,0))


def standing_barrier(p, n, beta):
    """Exact two-mode global minimax from centre to aperture, not just an inner peak."""
    validate(p,n,beta)
    a,b=p-1,n-1
    endpoint=(1-beta)**2
    radius,inner=None,None
    if beta>a/b:
        radius=(a/(b*beta))**(1/(b-a))
        inner=(1-a/b)**2*(a/(b*beta))**(2*a/(b-a))
    global_barrier=max(endpoint,inner if inner is not None else 0.)
    return dict(boundary_value=endpoint,interior_radius=radius,interior_peak=inner,
                global_barrier=global_barrier,
                controlling="interior" if inner is not None and inner>endpoint else "aperture")


def barrier_switch_beta(p, n):
    validate(p,n,0.)
    return brentq(lambda beta:standing_barrier(p,n,beta)["interior_peak"]-(beta-1)**2,1.,2.)


def angular_fraction(s, k):
    """Average_alpha min(1,k/(1-s*sin(alpha)^2)), for 0<=s<1, k>=0."""
    s,k=np.broadcast_arrays(np.asarray(s,dtype=float),np.asarray(k,dtype=float))
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(k)) or np.any((s<0)|(s>=1)|(k<0)):
        raise ValueError("Require 0<=rho^2<1 and finite k>=0")
    result=np.ones_like(s)
    low=(k<=1-s)&(k<1)
    result[low]=k[low]/np.sqrt(1-s[low])
    mid=(k>1-s)&(k<1)
    sm,km=s[mid],k[mid]
    v=np.sqrt(np.maximum(0.,sm+km-1))
    w=np.sqrt(1-km)
    # atan2 avoids cancellation of pi/2-alpha and overflow of tan(alpha).
    result[mid]=(2/math.pi)*(np.arctan2(v,w)+km/np.sqrt(1-sm)*np.arctan2(np.sqrt(1-sm)*w,v))
    return np.clip(result,0.,1.)


def _measure_args(eta, rho_i):
    if not math.isfinite(eta) or eta<0 or not math.isfinite(rho_i) or not 0<rho_i<1:
        raise ValueError("Require eta>=0 and 0<rho_i<1")


def saturation_beta(p,n,eta,rho_i=.9375):
    validate(p,n,0.)
    _measure_args(eta,rho_i)
    s=rho_i*rho_i
    return math.sqrt(max(0.,(eta-_one_minus_power(s,p-1))/_one_minus_power(s,n-1)))


def radial_splits(p,n,beta,eta,rho_i):
    """Locate all angular-branch transitions using two monotone equations."""
    validate(p,n,beta)
    _measure_args(eta,rho_i)
    si=rho_i*rho_i
    points=[0.,si]
    if eta==0:
        return points
    d=lambda s:float(_one_minus_power(s,p-1)+beta*beta*_one_minus_power(s,n-1))
    f0,f1=d(0)-eta,d(si)-eta
    if f0*f1<0:
        points.append(brentq(lambda s:d(s)-eta,0.,si,xtol=5e-15))
    # D/(1-s) is a positive-coefficient polynomial and is nondecreasing.
    q0=d(0)-eta
    q1=d(si)/(1-si)-eta
    if q0*q1<0:
        points.append(brentq(lambda s:d(s)/(1-s)-eta,0.,si,xtol=5e-15))
    return sorted(set(points))


@lru_cache(maxsize=12)
def _legendre(order):
    return leggauss(order)


def acceptance_probability(p,n,beta,eta,rho_i=.9375,order=64):
    """Continuous uniform-disk centre measure; independent of g at fixed eta."""
    validate(p,n,beta)
    _measure_args(eta,rho_i)
    if not isinstance(order,Integral) or order<4:
        raise ValueError("Quadrature order must be an integer >=4")
    if eta==0 or eta<=float(radial_margin(p,n,beta,rho_i)):
        return 1.
    points=radial_splits(p,n,beta,eta,rho_i)
    nodes,weights=_legendre(int(order))
    total=0.
    for left,right in zip(points,points[1:]):
        s=(left+right)/2+(right-left)*nodes/2
        d=_one_minus_power(s,p-1)+beta*beta*_one_minus_power(s,n-1)
        total+=(right-left)/2*float(np.dot(weights,angular_fraction(s,d/eta)))
    return float(np.clip(total/(rho_i*rho_i),0.,1.))


def acceptance_reference(p,n,beta,eta,rho_i=.9375):
    """Independent numerical polar double integral, no closed angular primitive."""
    validate(p,n,beta)
    _measure_args(eta,rho_i)
    if eta==0:
        return 1.
    def radial(rho):
        k=float(radial_margin(p,n,beta,rho))/eta
        split=[]
        if 1-rho*rho<k<1:
            split=[math.asin(math.sqrt((1-k)/(rho*rho)))]
        value=quad(lambda alpha:min(1.,k/(1-rho*rho*math.sin(alpha)**2)),
                   0.,math.pi/2,points=split,epsabs=2e-12,epsrel=2e-12)[0]
        return rho*(2/math.pi)*value
    points=[math.sqrt(s) for s in radial_splits(p,n,beta,eta,rho_i)[1:-1]]
    return (2/(rho_i*rho_i))*quad(radial,0.,rho_i,points=points,epsabs=2e-11,epsrel=2e-11)[0]
