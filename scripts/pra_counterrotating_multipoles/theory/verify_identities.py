"""Independent symbolic, direct RF-average and barrier tests for V5 theory (no RF trajectories)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import sympy as sp

from acceptance_integral import standing_barrier, energy_margin, potential

ROOT=Path(__file__).resolve().parents[3]
PAIRS=((2,3),(2,4),(3,6),(4,8),(4,12),(6,12))


def symbolic_checks():
    ar,ai,br,bi=sp.symbols("ar ai br bi",real=True)
    A,B=ar+sp.I*ai,br+sp.I*bi
    norm=lambda z:sp.expand(z*sp.conjugate(z))
    gradient_identity=sp.simplify(norm(A+B)+norm(A-B)-2*(norm(A)+norm(B)))
    x,y,vx,vy=sp.symbols("x y vx vy",real=True)
    cartesian=sp.expand((x*vx+y*vy)**2+(1-x*x-y*y)*(x*vy-y*vx)**2-
                        (x*x+y*y)*(vx*vx+vy*vy-(x*vy-y*vx)**2))
    r,R,E,m,L,a,b,beta=sp.symbols("r R E m L a b beta",positive=True)
    V=L*L/(2*m*r*r)+E*((r/R)**(2*a)+beta*beta*(r/R)**(2*b))
    expected=3*L*L/(m*r**4)+E/R**2*(2*a*(2*a-1)*(r/R)**(2*a-2)+beta*beta*2*b*(2*b-1)*(r/R)**(2*b-2))
    convex=sp.simplify(sp.diff(V,r,2)-expected)
    if any(v!=0 for v in (gradient_identity,cartesian,convex)):
        raise AssertionError("Symbolic identities failed")
    return dict(gradient_norm="0",cartesian_margin="0",effective_potential_second_derivative="0",
                convexity_assumptions="r>0,m,E,R>0;b>a>=1;beta>=0")


def polynomial_checks(c,s,z,phases):
    f,g=(c+1j*s)/2,(c-1j*s)/2
    dc=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(c))
    ds=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(s))
    df=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(f))
    dg=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(g))
    gradient_x=df+dg.conjugate()
    gradient_y=1j*(df-dg.conjugate())
    by_complex=(abs(gradient_x)**2+abs(gradient_y)**2)/4
    by_helicity=(abs(df)**2+abs(dg)**2)/2
    by_quadratures=(abs(dc)**2+abs(ds)**2)/4
    instantaneous=dc[:,None]*np.cos(phases)+ds[:,None]*np.sin(phases)
    # q^2/(2mOmega^2)*mean(E(t)^2), in units q^2 U^2/(mOmega^2 R^2).
    by_RF_average=np.mean(abs(instantaneous)**2,axis=1)/2
    norm=max(float(np.max(by_quadratures)),np.finfo(float).tiny)
    error=max(float(np.max(abs(v-by_quadratures)))/norm for v in (by_complex,by_helicity,by_RF_average))
    fv=np.polynomial.polynomial.polyval(z,f)
    gv=np.polynomial.polynomial.polyval(z,g)
    cv=np.polynomial.polynomial.polyval(z,c)
    sv=np.polynomial.polynomial.polyval(z,s)
    reference=(cv[:,None]*np.cos(phases)+sv[:,None]*np.sin(phases)).real
    decomposed=(fv[:,None]*np.exp(-1j*phases)+gv[:,None]*np.exp(1j*phases)).real
    potential_error=float(np.max(abs(reference-decomposed)))/max(float(np.max(abs(reference))),1e-100)
    if max(error,potential_error)>1e-10:
        raise AssertionError(f"RF-average/decomposition failed: {error}, {potential_error}")
    return dict(relative_Linf_energy_error=error,relative_Linf_potential_error=potential_error)


def run_verification():
    rng=np.random.default_rng(20261205)
    z=rng.uniform(.15,.999,384)*np.exp(1j*rng.uniform(0,2*math.pi,384))
    phases=2*math.pi*np.arange(128)/128+.271828
    checks={}
    for k in range(12):
        c=(rng.normal(size=17)+1j*rng.normal(size=17))/np.arange(1,18)**2
        s=(rng.normal(size=17)+1j*rng.normal(size=17))/np.arange(1,18)**2
        checks[f"random_complex_polynomial_{k}"]=polynomial_checks(c,s,z,phases+rng.uniform(0,6))
    for mesh in (50,35):
        data=json.loads((ROOT/f"outputs/abc_validation/direct_fem_validation/v2/h{mesh}_P4/diagnostic_N48.json").read_text())
        c=np.array(data["cosine_real"])+1j*np.array(data["cosine_imag"])
        s=np.array(data["sine_real"])+1j*np.array(data["sine_imag"])
        checks[f"FEM_h{mesh}_R_N48"]=polynomial_checks(c,s,z,phases)
        checks[f"FEM_h{mesh}_S_N48"]=polynomial_checks(np.zeros_like(c),s,z,phases)
    pair_errors=[]
    for p,n in PAIRS:
        for beta in (0.,.25,.65892,1.,3.):
            phi,psi=rng.uniform(-math.pi,math.pi,2)
            f,g=np.zeros(n+1,complex),np.zeros(n+1,complex)
            f[p]=np.exp(1j*phi)/p
            g[n]=beta*np.exp(1j*psi)/n
            c,s=f+g,1j*(g-f)
            result=polynomial_checks(c,s,z,phases)
            dc=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(c))
            ds=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(s))
            actual=(abs(dc)**2+abs(ds)**2)/2 # Divide by E*=g^2/2 (coupling factor cancels).
            expected=potential(p,n,beta,abs(z))
            error=float(np.max(abs(actual-expected)))/max(float(np.max(expected)),1e-100)
            # A standing drive with common temporal phase; spatial phase is arbitrary.
            standing_c=math.sqrt(2)*(f+g)
            dp=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(standing_c))
            theta=np.angle(z)
            standing_expected=expected+2*beta*abs(z)**(p+n-2)*np.cos((n-p)*theta+psi-phi)
            standing_error=float(np.max(abs(abs(dp)**2/2-standing_expected)))/max(float(np.max(expected)),1e-100)
            if max(error,standing_error)>1e-10:
                raise AssertionError("Pure-mode normalization/standing cross term failed")
            pair_errors.append(max(error,standing_error,result["relative_Linf_energy_error"]))
    rho=np.linspace(0,1,8193)
    barrier_max_error=0.
    for p,n in PAIRS:
        for beta in np.linspace(0,3,601):
            direct=float(np.max((rho**(p-1)-beta*rho**(n-1))**2))
            exact=standing_barrier(p,n,float(beta))["global_barrier"]
            barrier_max_error=max(barrier_max_error,abs(exact-direct))
            if exact+1e-12<direct or abs(exact-direct)>2e-6:
                raise AssertionError("Global standing barrier failed dense radial check")
    # An added higher order in an already occupied opposite family can LOWER Psi.
    point=.5
    Gprime=point**2
    delta_Gprime=-.5*point**3
    negative=2*Gprime*delta_Gprime+delta_Gprime**2
    if not negative<0:
        raise AssertionError("Occupied-family counterexample lost")
    # Independent exact oscillator solution for p=2,beta=0, including r0=0.
    xy=rng.normal(size=(1024,2))
    xy*=rng.uniform(0,.99,1024)[:,None]/np.linalg.norm(xy,axis=1)[:,None]
    xy[0]=0
    u=rng.normal(size=(1024,2))
    margin=energy_margin(2,3,0.,xy,u)
    gram=np.stack((np.sum(xy*xy,axis=1),np.sum(xy*u,axis=1),np.sum(xy*u,axis=1),np.sum(u*u,axis=1)),axis=1).reshape(-1,2,2)
    largest=np.linalg.eigvalsh(gram)[:,1]
    mask=abs(margin)>1e-10
    disagreement=int(np.count_nonzero((margin[mask]>0)!=(largest[mask]<1)))
    if disagreement:
        raise AssertionError("Energy criterion disagrees with exact harmonic orbits")
    result=dict(status="PASS",symbolic=symbolic_checks(),polynomial_RF_average_checks=checks,
                random_positions_per_check=len(z),RF_phase_samples=128,
                pure_pair_phase_max_error=max(pair_errors),
                standing_barrier_checks=6*601,standing_barrier_dense_radius_points=len(rho),
                standing_barrier_max_absolute_dense_gap=barrier_max_error,
                occupied_family_counterexample=dict(z=point,G="z^3/3",delta_G="-z^4/8",delta_derivative_norm_squared=negative),
                exact_harmonic_orbit_checks=1024,exact_harmonic_classification_disagreements=disagreement,
                scope="leading-averaged identities and exact harmonic check; no full RF integrations")
    return result


if __name__=="__main__":
    result=run_verification()
    out=ROOT/"outputs/pra_counterrotating_multipoles/v5/analysis/theory"
    out.mkdir(parents=True,exist_ok=True)
    (out/"identity_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="polynomial_RF_average_checks"},indent=2))
