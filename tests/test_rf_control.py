import math

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel, integrate_segment
from three_phase_trap.rf_control import RFDrive, ControlledRFModel, integrate_control_segment
from three_phase_trap.voltages import voltage_matrix


def mode(order=4, phase=0.0):
    c = np.zeros(order + 1, complex)
    s = c.copy()
    c[order] = 0.54
    s[order] = -0.54j
    return DimensionlessRFModel(c, s, 0.01, phase_rad=phase)


@pytest.mark.parametrize("shape", ["linear", "smoothstep"])
def test_phase_integrates_frequency_before_during_and_after_ramp(shape):
    drive = RFDrive(100., 250., 140., .2, .6, shape, phase_rad=.37)
    for t in (0., .1, .2, .33, .8, 1.1):
        expected = .37 + 2*math.pi*quad(drive.frequency, 0, t, points=[x for x in (.2,.8) if 0<x<t])[0]
        assert drive.phase(t) == pytest.approx(expected, rel=1e-12, abs=1e-12)
        eps = 1e-7
        derivative = (drive.phase(t+eps)-drive.phase(t-eps))/(2*eps)
        assert derivative == pytest.approx(2*math.pi*drive.frequency(t), rel=1e-7)


def test_linear_chirp_has_half_quadratic_phase_term():
    drive = RFDrive(100., 250., 140., ramp_duration_s=2., shape="linear")
    t = .73
    assert drive.phase(t) == pytest.approx(2*math.pi*(100*t + 10*t*t))
    assert not np.isclose(drive.phase(t), 2*math.pi*drive.frequency(t)*t)


def test_waveform_recovers_legacy_abc_and_alternating_electrodes():
    drive = RFDrive(1e5, 250., phase_rad=0.)
    t = np.linspace(0, 3e-5, 31)
    actual = drive.electrode_voltages(t, "R")
    assert np.allclose(actual[:, :3], voltage_matrix(t, 250., 1e5), atol=1e-11)
    assert np.allclose(actual, np.tile(actual[:, :3], (1,4)), atol=1e-11)
    assert np.max(abs(actual.sum(axis=1))) < 1e-10
    assert np.allclose(drive.electrode_voltages(t,"R",-1), actual[:, [0,2,1]*4])
    d = drive.electrode_voltages(t,"D")
    assert np.allclose(d[:, ::2], 250*np.sin(drive.phase(t))[:,None])
    assert np.allclose(d[:, 1::2], -d[:, ::2])
    standing = drive.electrode_voltages(t,"S")
    assert np.allclose(standing[:, 1], -.5*standing[:, 0])
    assert drive.electrode_voltages(0.,"R").shape == (12,)


def test_smooth_ramp_and_modulation_preserve_frequency_phase_relation():
    drive = RFDrive(100.,250.,140., .2,.6, modulation_depth=.1, modulation_frequency_hz=7.)
    times = np.array([0., .5, 1.])
    no_mod = RFDrive(100.,250.,140.,.2,.6)
    assert np.allclose(drive.phase(times), no_mod.phase(times))
    assert np.allclose(drive.amplitude(times),250*(1+.1*np.cos(2*np.pi*7*times)))
    # Zero endpoint slope is needed for the proposed smooth parameter ramps.
    eps = 1e-6
    for end in (.2,.8):
        assert abs((drive.frequency(end+eps)-drive.frequency(end-eps))/(2*eps)) < .001


@pytest.mark.parametrize("power", [0,1,2])
def test_compensation_and_fixed_reference_units(power):
    base = mode()
    drive = RFDrive(100.,250.,140., ramp_duration_s=.3, voltage_frequency_power=power)
    controlled = ControlledRFModel(base,drive,100.,250.)
    point = np.array([.4,.1])
    tau = 2*np.pi*100*.4
    assert controlled.pseudopotential(point,tau)/base.pseudopotential(point) == pytest.approx(1.4**(2*power-2))
    expected = -(base.coupling*1.4**power*base.gradient(point,drive.phase(.4)))
    assert np.allclose(controlled.acceleration(point,tau),expected,atol=1e-16)


def test_constant_control_matches_v12_trajectory_with_base_phase():
    base = mode(phase=.39)
    controlled = ControlledRFModel(base,RFDrive(100.,250.),100.,250.)
    y = np.array([.3,.1, .001,-.002])
    legacy = integrate_segment(base,y,0,5)
    new = integrate_control_segment(controlled,y,0,5)
    assert legacy.status == new.status == "retained"
    assert np.allclose(legacy.final_state,new.final_state,rtol=1e-10,atol=1e-12)


def test_chirp_segment_restart_keeps_global_phase():
    model = ControlledRFModel(mode(),RFDrive(100.,250.,140.,.01,.06,voltage_frequency_power=1),100.,250.)
    y = [.35,.1,.001,0.]
    whole = integrate_control_segment(model,y,0,12)
    first = integrate_control_segment(model,y,0,4.37)
    second = integrate_control_segment(model,first.final_state,4.37,12)
    assert whole.status == first.status == second.status == "retained"
    assert np.allclose(whole.final_state,second.final_state,rtol=1e-9,atol=1e-11)


def test_stationary_similarity_scales_voltage_time_and_initial_velocity():
    base = mode()
    initial = np.array([.35,.1,.003,-.002])
    factor = 1.4
    first = ControlledRFModel(base,RFDrive(100.,250.),100.,250.)
    second = ControlledRFModel(base,RFDrive(140.,250*factor**2),100.,250.)
    scaled_initial = initial.copy()
    scaled_initial[2:] *= factor
    a = integrate_control_segment(first,initial,0,6)
    b = integrate_control_segment(second,scaled_initial,0,6/factor)
    restored = b.final_state.copy()
    restored[2:] /= factor
    assert a.status == b.status == "retained"
    assert np.allclose(a.final_state,restored,rtol=1e-9,atol=1e-11)


def test_chirp_matches_independent_dimensional_quadrupole_equation():
    # Independent SI force, not the RF polynomial or its gradient implementation.
    frequency, voltage, radius, mass, charge = 17., 3., .1, 2., 1.
    omega = 2*np.pi*frequency
    c, s = np.zeros(3,complex), np.zeros(3,complex)
    c[2],s[2] = .2,-.2j
    base = DimensionlessRFModel.from_physical(
        c,s,charge_c=charge,mass_kg=mass,voltage_v=voltage,omega_rad_s=omega,
        length_m=radius,reference_radius_m=radius,aperture_m=radius)
    drive = RFDrive(frequency,voltage,23.,.02,.04,voltage_frequency_power=1)
    model = ControlledRFModel(base,drive,frequency,voltage)
    initial = np.array([.3,.1,.001,-.002])
    units = np.array([radius,radius,radius*omega,radius*omega])

    def dimensional_rhs(t,y):
        x,yy = y[:2]
        angle = drive.phase(t)
        prefactor = -charge/mass*2*.2*drive.amplitude(t)/radius**2
        return [y[2],y[3],prefactor*(x*np.cos(angle)+yy*np.sin(angle)),
                prefactor*(-yy*np.cos(angle)+x*np.sin(angle))]

    end_time = .1
    independent = solve_ivp(dimensional_rhs,(0,end_time),initial*units,method="DOP853",
                            rtol=1e-12,atol=1e-14,max_step=1/23/128)
    controlled = integrate_control_segment(model,initial,0,end_time*frequency,
                                            steps_per_fast_cycle=128,rtol=1e-12,atol=1e-14)
    assert independent.success and controlled.status == "retained"
    assert np.allclose(controlled.final_state,independent.y[:,-1]/units,rtol=1e-9,atol=1e-11)


def test_control_reuses_continuous_first_exit_event():
    model = ControlledRFModel(mode(),RFDrive(100.,250.,140.,ramp_duration_s=.01),100.,250.)
    result = integrate_control_segment(model,[.99,0.,.15,0.],0,1)
    assert result.status == "escaped"
    assert 0 < result.escape_period < 1
    assert np.linalg.norm(result.final_state[:2]) == pytest.approx(1.,abs=1e-10)


@pytest.mark.parametrize("kwargs", [
    {"frequency_hz":0.}, {"final_frequency_hz":-1.}, {"ramp_duration_s":0.},
    {"modulation_depth":1.}, {"modulation_depth":.1}, {"phase_rad":float("nan")},
    {"shape":"unknown"}, {"voltage_frequency_power":3},
])
def test_invalid_drive_is_rejected(kwargs):
    args = dict(frequency_hz=100.,voltage_v=250.)
    args.update(kwargs)
    with pytest.raises(ValueError):
        RFDrive(**args)
