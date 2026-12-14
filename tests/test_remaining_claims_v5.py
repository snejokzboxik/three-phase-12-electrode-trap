"""Independent checks of G's arbitrary-field flow, phase and domain policy."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts/pra_counterrotating_multipoles'),str(ROOT/'src')]
import ctypes
import math
import numpy as np
import pytest
from scipy.integrate import solve_ivp
import run_remaining_average as a
from three_phase_trap.counterrotating import field_derivatives,centre_to_lab
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel


def native_rhs(m,y):
    P=ctypes.POINTER(ctypes.c_double);co=a.c.packed(m);y=np.ascontiguousarray(y);out=np.empty(4)
    a.library().remaining_rhs(len(m.cosine),co.ctypes.data_as(P),m.coupling,a.G,y.ctypes.data_as(P),out.ctypes.data_as(P))
    return out


@pytest.mark.parametrize('scheme,variant',[('R','n4'),('S','n4'),('R','full'),('S','full')])
def test_full_complex_force_and_independent_flow(scheme,variant):
    m,_,_=a.f.model(scheme,variant);y=np.array([.34,-.27,.1,.07])
    gc,Hc,_=field_derivatives(m,y[:2],0.);gs,Hs,_=field_derivatives(m,y[:2],math.pi/2)
    expected=-(m.coupling/a.G)**2/2*(Hc@gc+Hs@gs)
    np.testing.assert_allclose(native_rhs(m,y)[2:],expected,rtol=3e-13,atol=2e-15)
    def rhs(t,x):
        gc,Hc,_=field_derivatives(m,x[:2],0.);gs,Hs,_=field_derivatives(m,x[:2],math.pi/2)
        return np.r_[x[2:],-(m.coupling/a.G)**2/2*(Hc@gc+Hs@gs)]
    duration=a.G*2*math.pi*5
    reference=solve_ivp(rhs,[0,duration],y,method='DOP853',rtol=2e-13,atol=2e-15).y[:,-1]
    actual=a.integrate(m,y,horizon=5)
    assert actual['centre_status']==actual['m3_status']=='retained'
    np.testing.assert_allclose(actual['final_state'],reference,rtol=1e-10,atol=1e-12)
    assert actual['max_energy_error']<1e-10


def constant_gradient(phase=0.):
    return DimensionlessRFModel(np.array([0.,1.],complex),np.zeros(2,complex),.2,phase_rad=phase)


def test_hidden_reconstructed_exit_actual_fast_phase():
    m=constant_gradient(math.pi/2)
    actual=a.integrate(m,[.9,0.,0.,0.],horizon=1)
    assert actual['centre_status']=='retained' and actual['m3_status']=='escaped'
    assert abs(actual['m3_exit_RF']-7/12)<2e-9
    # Both RF-period endpoints are inside; endpoint-only logic would miss it.
    assert abs(.9+.2*math.cos(m.phase_rad))<1
    assert abs(.9+.2*math.cos(2*math.pi+m.phase_rad))<1


def test_domain_loss_is_unknown_not_escape():
    m=constant_gradient(math.pi)
    actual=a.integrate(m,[.9,0.,1/a.G,0.],horizon=.1)
    assert actual['centre_status']=='escaped'
    assert abs(actual['centre_exit_RF']-.1/(2*math.pi))<2e-9
    assert actual['m3_status']=='domain_unresolved' and actual['m3_exit_RF'] is None


def test_complete_inverse_recovers_launch_and_partial_flags():
    lab=np.array([.5,.4,.003,-.002]);m,_,_=a.f.model('R','full')
    slow,error=a.launch(m,lab,1,1);assert not error
    centre=slow.copy();centre[2:]*=a.G
    recovered,_=centre_to_lab(m,centre,0.)
    np.testing.assert_allclose(recovered,lab,rtol=0,atol=3e-13)
    uncorrected,error=a.launch(m,lab,0,0)
    np.testing.assert_array_equal(uncorrected[:2],lab[:2])
    np.testing.assert_allclose(uncorrected[2:]*a.G,lab[2:],rtol=2e-16)


def test_standing_position_flag_is_exact_duplicate():
    m,_,_=a.f.model('S','full');lab=np.array([.5,.4,.003,-.002])
    for vel in (0,1):
        np.testing.assert_array_equal(a.launch(m,lab,0,vel)[0],a.launch(m,lab,1,vel)[0])


def test_pure_n4_is_central_but_full_field_is_not_assumed_central():
    m,_,_=a.f.model('R','n4');y=np.array([.43,.31,.2,-.15]);acc=native_rhs(m,y)[2:]
    assert abs(y[0]*acc[1]-y[1]*acc[0])<1e-13
    m,_,_=a.f.model('S','full');acc=native_rhs(m,y)[2:]
    assert abs(y[0]*acc[1]-y[1]*acc[0])>1e-7


def test_survival_event_and_censor_are_distinct_from_unresolved():
    from analyze_remaining_claims import indicator
    assert indicator(dict(escape_RF=1500.,reached_RF=1500.),1000)=='retained'
    assert indicator(dict(escape_RF=1500.,reached_RF=1500.),1500)=='escaped'
    assert indicator(dict(escape_RF=None,reached_RF=100000.),100000)=='retained'
    assert indicator(dict(escape_RF=None,reached_RF=2500.),3000)=='unresolved'


def test_domain_unknown_does_not_become_a_loss_or_a_false_CI():
    from analyze_remaining_claims import paired
    x={i:'retained' for i in range(1024)};y=x.copy();x[0]='domain_unresolved'
    effect,reps=paired(x,y)
    assert effect['delta_pp'] is None and effect['CI95_low_pp'] is None
    assert effect['unresolved_pairs']==1
    assert effect['delta_lower_pp']==-100/1024 and effect['delta_upper_pp']==0


def test_launch_factorial_design_and_exact_deduplication():
    reg=a.c.read_json(a.OUT/'registry.json')
    assert len(reg['labels'])==32 and len(reg['groups'])==12
    assert reg['unique_integrations']==12288 and reg['requests']==32768
    for scheme in 'RS':
        for variant in ('n4','full'):
            subset=[x for x in reg['labels'] if x['scheme']==scheme and x['variant']==variant]
            assert {(x['position_correction'],x['velocity_correction'],x['lab_event']) for x in subset}=={(p,v,e) for p in (0,1) for v in (0,1) for e in (0,1)}
