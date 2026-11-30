import numpy as np
import pytest
from scipy.integrate import quad

from three_phase_trap.control_analysis import leading_radial_period, phase_aware_trend, radial_turning_diagnostics
from three_phase_trap.rf_control import RFDrive, ControlledRFModel, integrate_control_segment, integrate_control_trace_segment
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel


def mode(order=4):
    c,s = np.zeros(order+1,complex),np.zeros(order+1,complex)
    c[order],s[order] = .54,-.54j
    return DimensionlessRFModel(c,s,.01)


@pytest.mark.parametrize("shape",["linear","smoothstep"])
@pytest.mark.parametrize("power",[0,1,2])
def test_scalar_drive_agrees_with_vector_law_across_ramp_boundaries(shape,power):
    drive = RFDrive(1e5,250.,8e4,.0002,.0006,shape,.8,power,.3,.1,1000.,.7)
    times = np.array([-.001,0.,.0002,.00033,.0008,.0012])
    actual = np.array([drive.sample(float(t)) for t in times])
    expected = np.column_stack((drive.phase(times),drive.amplitude(times),drive.frequency(times)))
    assert np.allclose(actual,expected,rtol=2e-14,atol=1e-11)


def test_dense_trace_matches_existing_solver_and_restart_with_chirp():
    model = ControlledRFModel(mode(),RFDrive(100.,250.,80.,.02,.04),100.,250.)
    initial = [.35,.1,.003,-.001]
    old = integrate_control_segment(model,initial,0,10)
    trace = integrate_control_trace_segment(model,initial,0,10)
    a = integrate_control_trace_segment(model,initial,0,3.37)
    b = integrate_control_trace_segment(model,a.states[-1],3.37,10)
    assert old.status == trace.status == a.status == b.status == "retained"
    assert trace.states.shape == (321,4)
    assert trace.reference_cycles[-1] == pytest.approx(10.)
    assert np.allclose(trace.states[-1],old.final_state,atol=1e-11,rtol=1e-9)
    assert np.allclose(trace.states[-1],b.states[-1],atol=1e-11,rtol=1e-9)


def test_dense_trace_contains_exact_first_exit_state():
    model = ControlledRFModel(mode(),RFDrive(100.,250.),100.,250.)
    trace = integrate_control_trace_segment(model,[.99,0,.15,0],0,2)
    assert trace.status == "escaped"
    assert 0 < trace.reference_cycles[-1] < 2
    assert np.linalg.norm(trace.states[-1,:2]) == pytest.approx(1.,abs=1e-10)


def test_phase_aware_filter_recovers_slow_trend_during_chirp():
    t = np.linspace(0,.2,2049)
    drive = RFDrive(100.,250.,140.,.02,.14)
    phase = drive.phase(t)
    slow = np.column_stack((1+.2*t+.03*t*t,-.4+.1*t-.02*t*t))
    fast = np.column_stack(((.1+.03*t)*np.cos(phase),(.04-.01*t)*np.sin(phase)))
    trend = phase_aware_trend(t,slow+fast,phase,centre_stride=64)
    centres = trend["time_s"]
    expected = np.column_stack((1+.2*centres+.03*centres**2,-.4+.1*centres-.02*centres**2))
    assert np.allclose(trend["position_m"],expected,atol=2e-14,rtol=0)
    assert np.allclose(trend["velocity_m_s"],np.column_stack((.2+.06*centres,.1-.04*centres)),atol=2e-11,rtol=0)
    expected_micro = np.sqrt(((.1+.03*centres)**2+(.04-.01*centres)**2)/2)
    assert np.allclose(trend["micromotion_rms_m"],expected_micro,atol=2e-14,rtol=0)


def test_turning_diagnostics_distinguishes_radial_half_period_and_line_precession():
    period,precession = .7,.21
    t = np.linspace(0,3.,6001)
    y = .004*np.cos(2*np.pi*t/period)[:,None]*np.column_stack((np.cos(precession*t),np.sin(precession*t)))
    trend = {"time_s":t,"position_m":y,"micromotion_rms_m":np.full(len(t),1e-5)}
    result = radial_turning_diagnostics(trend,period)
    assert result["full_period_s"] == pytest.approx(period,rel=1e-9)
    assert result["precession_rad_s"] == pytest.approx(precession,rel=1e-8)
    assert result["mean_turning_radius_m"] == pytest.approx(.004,rel=1e-8)
    with pytest.raises(ValueError,match="radial maxima"):
        radial_turning_diagnostics(trend,period,start_s=2.8)


def test_leading_radial_period_matches_energy_quadrature():
    base = mode(4)
    a = .5
    p = 6
    k = base.pseudopotential([1.,0.])
    numerical = 4*quad(lambda z:1/np.sqrt(2*k*(a**p-z**p)),0,a,epsabs=1e-8)[0]/(2*np.pi*100.)
    assert leading_radial_period(base,a,4,100.) == pytest.approx(numerical,rel=1e-10)
