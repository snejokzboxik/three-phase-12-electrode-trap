"""Independent analytic limits for importing acceleration spectra into V5 APIs."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/pra_counterrotating_multipoles'),str(ROOT/'scripts')]
sys.path.insert(0,str(ROOT/'scripts/pra_counterrotating_multipoles/theory'))
import math
import numpy as np
import pytest
from three_phase_trap.external_spectral import rf_model,envelopes,effective_radii,radial_predictions
from three_phase_trap.counterrotating import ideal_model,field_derivatives,centre_to_lab
from acceptance_integral import energy_margin
from import_external_multipoles import safe_member


@pytest.mark.parametrize('p,n,beta,phase',[(2,3,0.,0.),(2,4,.65,1.3),(4,8,.65892,.5),(6,12,1.15,2.)])
def test_adapter_recovers_independent_existing_pure_field(p,n,beta,phase):
    g=.020672421867225108;terms=[[p,0,g,0,0],[n,0,0,0,-g*beta]]
    actual=rf_model(terms,phase);reference=ideal_model(p,n,beta,g,phase_rad=phase)
    for tau in (0.,.37,11.):
        a=field_derivatives(actual,[.43,-.29],tau);b=field_derivatives(reference,[.43,-.29],tau)
        for x,y in zip(a,b):np.testing.assert_allclose(x,reference.coupling*y,rtol=3e-14,atol=2e-17)
    state=np.array([.43,-.29,.002,-.001])
    np.testing.assert_allclose(centre_to_lab(actual,state,0.)[0],centre_to_lab(reference,state,0.)[0],rtol=3e-15,atol=2e-17)


def test_bare_prediction_includes_angular_momentum():
    rng=np.random.default_rng(42);p,n,beta,g,eta=4,8,.65892,.02,1.2
    z=rng.uniform(-.6,.6,(200,2));u=rng.normal(0,.35,(200,2));starts=np.c_[z,u];terms=[[p,0,g,0,0],[n,0,0,0,-g*beta]]
    predicted=radial_predictions(terms,g,eta,starts)[0]
    expected=energy_margin(p,n,beta,z,np.sqrt(eta)*u)>0
    np.testing.assert_array_equal(predicted,expected)


def test_effective_radius_pure_quadrupole_exact_limit():
    g=.2;terms=[[2,0,g,0,0]];_,amu,aeff=effective_radii(terms)
    assert abs(amu-1/(1+g))<2e-14 and aeff==amu
    _,_,aeff=effective_radii([[2,0,.4,0,0]])
    assert aeff==0  # Empirical cutoff excludes centre; not a physical escape.


def test_envelopes_use_both_families_even_at_same_order():
    terms=[[3,.01,.02,-.03,.04]];z=.4+.2j
    mu,chi=envelopes(terms,z)
    assert abs(mu-(abs(.01+.02j)+abs(-.03+.04j))*abs(z)**2)<1e-16
    assert abs(chi-2*(abs(.01+.02j)+abs(-.03+.04j))*abs(z))<1e-16


def test_noncentral_spectrum_does_not_get_a_radial_aperture():
    with pytest.raises(ValueError):effective_radii([[3,.02,0,0,0],[5,.01,.02,0,0]])


@pytest.mark.parametrize('name',['../evil','V10_general/../../evil','/V10_general/evil','V10_general/C:/evil','V10_general\\evil'])
def test_import_rejects_escape_paths(name):
    with pytest.raises(ValueError):safe_member(name,'V10_general')
