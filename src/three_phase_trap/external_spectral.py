"""Explicit adapter for collaborator acceleration spectra; does not alter V5.

Each [k, Re f, Im f, Re h, Im h] gives f_k*z**(k-1), h_k*z**(k-1).
Unlike V5 potential coefficients these already include coupling and degree.
The chi threshold is an empirical model parameter, never an RF certificate.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import brentq
from .dimensionless_dynamics_v12 import DimensionlessRFModel


def coefficients(terms):
    terms=list(terms)
    if not terms:raise ValueError('Nonempty acceleration spectrum required')
    orders=[int(t[0]) for t in terms]
    if any(k<2 or k!=t[0] for k,t in zip(orders,terms)) or len(set(orders))!=len(orders):raise ValueError('Distinct integer orders >=2 required')
    f=np.zeros(max(orders)+1,complex);h=f.copy()
    for k,fr,fi,hr,hi in terms:
        if not np.isfinite([fr,fi,hr,hi]).all():raise ValueError('Finite coefficients required')
        f[int(k)]=complex(fr,fi);h[int(k)]=complex(hr,hi)
    return f,h


def rf_model(terms,phase=0.):
    f,h=coefficients(terms);k=np.arange(len(f));co=np.zeros_like(f);si=co.copy()
    co[2:]=(f[2:]+h[2:])/k[2:];si[2:]=1j*(h[2:]-f[2:])/k[2:]
    return DimensionlessRFModel(co,si,1.,phase_rad=float(phase),name='external_acceleration_spectrum')


def values(terms,z):
    f,h=coefficients(terms);z=np.asarray(z,complex)
    # f[k] labels potential order k, so the acceleration power is k-1.
    fv=np.polynomial.polynomial.polyval(z,f[1:]);hv=np.polynomial.polynomial.polyval(z,h[1:])
    df=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(f[1:]));dh=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(h[1:]))
    return fv,hv,df,dh


def envelopes(terms,z):
    f,h,df,dh=values(terms,z)
    return abs(f)+abs(h),abs(df)+abs(dh)


def centre_launch(terms,g,eta,start,phase=0.):
    if not math.isfinite(g) or g<=0 or not math.isfinite(eta) or eta<0:raise ValueError('g>0 and eta>=0 required')
    x=np.asarray(start,float)
    if x.shape!=(4,) or not np.isfinite(x).all():raise ValueError('Finite centre and unit-velocity state required')
    return np.r_[x[:2],x[2:]*g*math.sqrt(eta)]


def radial(terms):
    f,h=coefficients(terms)
    return bool(np.count_nonzero(f)<=1 and np.count_nonzero(h)<=1)


def effective_radii(terms,chi_star=.244):
    if not radial(terms):raise ValueError('A single radial effective aperture is invalid for a general spectrum')
    if not math.isfinite(chi_star) or chi_star<=0:raise ValueError('Positive empirical chi threshold required')
    mu=lambda r:float(envelopes(terms,complex(r))[0]);chi=lambda r:float(envelopes(terms,complex(r))[1])
    amu=brentq(lambda r:r+mu(r)-1.,0.,1.,xtol=5e-15)
    achi=1. if chi(1.)<=chi_star else 0. if chi(0.)>chi_star else brentq(lambda r:chi(r)-chi_star,0.,1.,xtol=5e-15)
    return 1.,amu,min(amu,achi)


def radial_predictions(terms,g,eta,starts,chi_star=.244):
    if not radial(terms):raise ValueError('Angular momentum criterion requires a central averaged field')
    starts=np.asarray(starts,float);z=starts[:,0]+1j*starts[:,1];u=starts[:,2]+1j*starts[:,3]
    f,h,_,_=values(terms,z);energy=(abs(f)**2+abs(h)**2)/g**2+eta*abs(u)**2;L2=eta*np.imag(np.conj(z)*u)**2
    result=[]
    for radius in effective_radii(terms,chi_star):
        if radius==0:result.append(np.zeros(len(z),bool));continue
        ff,hh,_,_=values(terms,complex(radius));bound=(abs(ff)**2+abs(hh)**2)/g**2+L2/radius**2
        result.append((abs(z)<radius)&(energy<bound))
    return np.asarray(result)
