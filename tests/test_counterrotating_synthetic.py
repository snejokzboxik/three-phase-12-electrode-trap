"""Stage D checks against exact oscillator motion and independent SciPy flow."""
import ctypes
import math
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/pra_counterrotating_multipoles'))
import averaged_synthetic as a


@pytest.fixture(scope='module',autouse=True)
def compiled():
    a.build();a.library()


def mode(p=2,n=None,beta=0.,g=.02,phase=0.):
    return dict(p=p,n=n,beta=beta,g=g,phase_rad=phase,eta=1.)


def exact(y,sigma):
    return np.r_[y[:2]*np.cos(sigma)+y[2:]*np.sin(sigma),
                 -y[:2]*np.sin(sigma)+y[2:]*np.cos(sigma)]


@pytest.mark.parametrize('phase',[0.,.9,math.pi,4.7])
def test_reconstruction_matches_python_map(phase):
    m=mode(4,12,.65892,phase=phase)
    model=a.c.ideal_model(m['p'],m['n'],m['beta'],m['g'],phase_rad=phase)
    state=np.array([.81,-.22,.3,.2]);tau=13.7
    lab,_=a.c.centre_to_lab(model,np.r_[state[:2],m['g']*state[2:]],tau)
    radius=a.library().reconstructed_radius(4,12,.65892,.02,phase,state.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),tau)
    assert radius==pytest.approx(np.linalg.norm(lab[:2]),abs=3e-15)


def test_exact_oscillator_retained_endpoint():
    y=np.array([.4,.1,.15,.3]);m=mode();horizon=80.
    result=a.integrate(m,y,horizon=horizon,max_step=.4)
    assert result['centre_status']==result['m3_status']=='retained'
    assert np.max(abs(np.array(result['final_slow_state'])-exact(y,m['g']*2*math.pi*horizon)))<2e-10
    assert result['max_energy_error_Estar']<1e-10
    assert result['max_j_error']<1e-10


def test_finite_horizon_not_energetic_accessibility():
    y=np.array([.8,0.,.8,0.]);m=mode()
    short=a.integrate(m,y,horizon=.01)
    long=a.integrate(m,y,horizon=10.)
    root=brentq(lambda s:np.linalg.norm(exact(y,s)[:2])-1,0.,math.pi/4)
    assert short['centre_status']=='retained'
    assert long['centre_status']=='escaped'
    assert long['centre_exit_RF']==pytest.approx(root/m['g']/2/math.pi,abs=2e-9)


def test_hidden_m3_exit_with_never_exiting_centre():
    y=np.array([.99,0.,0.,.99]);m=mode();model=a.c.ideal_model(2,None,0.,.02)
    def radial(rf):
        z=exact(y,.02*2*math.pi*rf)
        return np.linalg.norm(a.c.centre_to_lab(model,np.r_[z[:2],.02*z[2:]],2*math.pi*rf)[0][:2])-1
    grid=np.linspace(0,1,4097);values=[radial(x) for x in grid]
    i=next(i for i in range(len(grid)-1) if values[i]<=0<values[i+1])
    expected=brentq(radial,grid[i],grid[i+1],xtol=1e-14)
    assert radial(0)<0 and radial(1)<0
    for step in (.5,.25,.125):
        result=a.integrate(m,y,horizon=1.,max_step=step)
        assert result['centre_status']=='retained'
        assert result['m3_status']=='escaped'
        assert result['m3_exit_RF']==pytest.approx(expected,abs=2e-9)


def test_nonlinear_central_flow_independent_scipy():
    m=mode(4,8,.65892);y=np.array([.7,.1,.2,-.3]);duration=.02*2*math.pi*20
    def rhs(t,z):
        r2=z[0]**2+z[1]**2
        return np.r_[z[2:],-(3*r2**2+7*.65892**2*r2**6)*z[:2]]
    ref=solve_ivp(rhs,(0,duration),y,method='DOP853',rtol=2e-13,atol=2e-15,max_step=.01)
    result=a.integrate(m,y,horizon=20.)
    assert result['centre_status']==result['m3_status']=='retained'
    assert np.max(abs(np.array(result['final_slow_state'])-ref.y[:,-1]))<3e-10


def test_initial_events_separate():
    result=a.integrate(mode(),[1.01,0,0,0],horizon=1.)
    assert result['centre_status']=='initial_exit'
    # phase=0 displacement is transverse, so the lab also starts outside.
    assert result['m3_status']=='initial_exit'
    assert result['centre_exit_RF']==result['m3_exit_RF']==0.
