"""FEM sampler equivalence and genuinely nonradial minimax controls."""
from pathlib import Path
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/pra_counterrotating_multipoles'))
import build_geometry_fem as e
from analyze_geometry_fields import minimax_grid
from acceptance_integral import standing_barrier


def test_native_sampler_against_authenticated_full_mesh_samples():
    sector=e.verified_sector(1.5,50);sampler=e.SectorSampler(sector)
    with np.load(e.assets(1.5,50)[1].parent/'common_samples.npz') as data:
        points=data['points_m'][::19];H,grad=sampler.sample(points)
        actual=np.stack((-250*grad.imag,-250*grad.real),axis=-1)
        reference=data['field'][::19]
        assert np.linalg.norm(actual-reference)/np.linalg.norm(reference)<1e-10
        assert np.max(abs(250*np.stack((H.imag,H.real),axis=-1)-data['phi'][::19]))<1e-8


def test_cyclic_phase_and_gradient_rotation():
    sampler=e.SectorSampler(e.verified_sector(1.5,50))
    xy=np.array([[.0021,.00031],[.006,.0007]])
    angle=np.pi/6;rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    H,g=sampler.sample(xy);Hr,gr=sampler.sample(xy@rot.T)
    assert np.max(abs(Hr-e.RHO*H))<1e-13
    assert np.max(abs(gr-e.RHO*(g@rot.T)))<1e-10


def test_minimax_radial_and_seam_topology():
    r=np.linspace(0,1,65)[:,None];theta=np.arange(128)[None,:]*2*np.pi/128
    values=r*r+np.zeros_like(theta)
    assert minimax_grid(values)==pytest.approx(1.,abs=1e-15)
    spiral=r*r+4*r*r*np.sin(theta-6*r-1)**2
    barrier=minimax_grid(spiral);ray=float(np.min(np.max(spiral,axis=0)))
    assert barrier<1.005
    assert ray>barrier+.08


@pytest.mark.parametrize('beta',[.25,.65892,1.])
def test_standing_two_mode_global_barrier(beta):
    r=np.linspace(0,1,385)[:,None];theta=np.arange(720)[None,:]*2*np.pi/720
    # |rho^3 exp(3i theta)-beta rho^7 exp(-7i theta)|^2.
    values=abs(r**3*np.exp(3j*theta)-beta*r**7*np.exp(-7j*theta))**2
    numerical=minimax_grid(values)
    analytic=standing_barrier(4,8,beta)['global_barrier']
    assert abs(numerical-analytic)<2e-5


def test_compiled_backend_evaluates_full_N96_coefficients():
    from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
    from three_phase_trap.compiled_acceptance import compiled_rhs,library
    cosine=np.zeros(97,complex);sine=np.zeros(97,complex)
    cosine[4]=.5j;cosine[96]=.002+.003j;sine[4]=.5;sine[96]=-.001+.002j
    model=DimensionlessRFModel(cosine,sine,.01);library()
    for angle in (.12,1.3,4.2):
        state=np.array([.94,.23,0.,0.])
        assert np.max(abs(compiled_rhs(model,state,angle)[2:]-model.acceleration(state[:2],angle)))<1e-14
