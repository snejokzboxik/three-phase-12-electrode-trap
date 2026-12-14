"""Independent exact cases and limiting behaviours for the averaged V5 theory."""
from pathlib import Path
import math
import sys

import numpy as np
import pytest
from scipy.integrate import quad

THEORY=Path(__file__).resolve().parents[1]/"scripts/pra_counterrotating_multipoles/theory"
sys.path.insert(0,str(THEORY))
import acceptance_integral as a
from verify_identities import run_verification


@pytest.mark.parametrize("p,n",[(2,3),(2,4),(3,6),(4,8),(4,12),(6,12)])
def test_closed_angular_primitive_against_direct_integration(p,n):
    for rho in (0.,.2,.7,.9375):
        for k in (.01,(1-rho*rho)/2,1-rho*rho,(2-rho*rho)/2,1.,2.):
            breaks=[]
            if 1-rho*rho<k<1:
                breaks=[math.asin(math.sqrt((1-k)/(rho*rho)))]
            numerical=2/math.pi*quad(lambda alpha:min(1.,k/(1-rho*rho*math.sin(alpha)**2)),
                                     0,math.pi/2,points=breaks,epsabs=1e-12)[0]
            assert float(a.angular_fraction(rho*rho,k))==pytest.approx(numerical,abs=2e-12)


@pytest.mark.parametrize("p,n,beta,eta",[(2,3,0.,1.),(2,4,.65892,1.),(3,6,.25,.25),
    (4,8,.65892,1.),(4,12,1.,2.3),(6,12,.25,1.),(6,12,0.,100.)])
def test_single_quadrature_against_independent_double_integral(p,n,beta,eta):
    p64=a.acceptance_probability(p,n,beta,eta,order=64)
    p128=a.acceptance_probability(p,n,beta,eta,order=128)
    reference=a.acceptance_reference(p,n,beta,eta)
    assert abs(p128-p64)<1e-5
    assert abs(p128-reference)<2e-9


def test_quadrupole_exact_probability_and_origin_limit():
    for eta in (1.,3.,100.):
        si=.9375**2
        exact=2*(1-(1-si)**1.5)/(3*si*eta)
        assert a.acceptance_probability(2,4,0.,eta)==pytest.approx(exact,abs=1e-13)
    assert a.acceptance_probability(4,8,.25,2.,rho_i=1e-5)==pytest.approx((1+.25**2)/2,abs=1e-9)
    assert a.acceptance_probability(4,8,.25,0.)==1.


@pytest.mark.parametrize("p,n",[(2,3),(2,4),(3,6),(4,8),(4,12),(6,12)])
def test_measure_saturation_monotonicity_and_large_energy(p,n):
    values=[a.acceptance_probability(p,n,beta,1.) for beta in (0.,.1,.25,.65892,1.,2.)]
    assert np.all(np.diff(values)>=-1e-13)
    beta_sat=a.saturation_beta(p,n,1.)
    assert a.acceptance_probability(p,n,beta_sat+1e-12,1.)==1.
    assert a.acceptance_probability(p,n,0.,1e8)<1e-7
    d=float(a.radial_margin(p,n,0.,.9375))
    assert a.acceptance_probability(p,n,0.,d)==1.
    assert a.acceptance_probability(p,n,0.,d*1.1)<1.


def test_margin_angular_momentum_origin_and_boundary_band():
    xy=np.array([[0.,0.],[.3,0.],[.3,0.]])
    velocity=np.array([[0.,0.],[math.sqrt(1-.3**2),0.],[0.,.3]])
    margin=a.energy_margin(2,4,0.,xy,velocity)
    assert a.classify_margin(margin).tolist()==[1,0,1]
    assert a.classify_margin(np.array([-1e-11,0.,1e-11])).tolist()==[0,0,0]
    # Exact x=.3*cos(sigma)+sqrt(.91)*sin(sigma) touches R at a simple outer turn.
    time=math.atan2(math.sqrt(.91),.3)
    assert .3*math.cos(time)+math.sqrt(.91)*math.sin(time)==pytest.approx(1.)
    assert -.3*math.sin(time)+math.sqrt(.91)*math.cos(time)==pytest.approx(0.,abs=1e-14)


def test_fixed_centre_set_inclusion_is_pointwise():
    rng=np.random.default_rng(90512)
    xy=rng.uniform(-.6,.6,(2048,2))
    velocity=rng.uniform(-2,2,(2048,2))
    m0=a.energy_margin(4,8,0.,xy,velocity)
    m1=a.energy_margin(4,8,.65892,xy,velocity)
    np.testing.assert_allclose(m1-m0,.65892**2*(1-np.linalg.norm(xy,axis=1)**14),rtol=1e-12,atol=2e-15)
    assert np.all((m0>1e-10)<=(m1>1e-10))


def test_global_barrier_can_be_controlled_by_aperture_after_inner_peak_appears():
    low=a.standing_barrier(4,8,.65892)
    strong=a.standing_barrier(4,8,3.)
    assert low["controlling"]=="interior"
    assert strong["interior_peak"]<1 and strong["global_barrier"]==4
    assert a.standing_barrier(4,8,2.)["global_barrier"]==1
    assert a.standing_barrier(4,8,3/7)["interior_radius"] is None
    assert 1<a.barrier_switch_beta(4,8)<2


def test_symbolic_direct_RF_average_FEM_and_exact_orbit_checks():
    result=run_verification()
    assert result["status"]=="PASS"
    assert result["occupied_family_counterexample"]["delta_derivative_norm_squared"]<0
    assert result["exact_harmonic_classification_disagreements"]==0


@pytest.mark.parametrize("args",[(1,4,0.),(4,4,0.),(2.,4,0.),(2,4,-1.),(True,4,0.)])
def test_invalid_orders_or_amplitudes_rejected(args):
    with pytest.raises(ValueError):
        a.acceptance_probability(*args,1.)
