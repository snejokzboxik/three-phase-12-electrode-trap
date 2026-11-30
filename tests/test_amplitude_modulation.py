from dataclasses import replace,asdict
import json
import numpy as np
import pytest
from three_phase_trap.amplitude_modulation import AMPulseDrive,radial_power_response
from three_phase_trap.rf_control import RFDrive,ControlledRFModel,integrate_control_trace_segment
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel


def test_pulse_scalar_array_phase_and_serialization():
    drive=AMPulseDrive(.15,7.,.2,.1,.4,frequency_hz=100.)
    assert AMPulseDrive(**json.loads(json.dumps(asdict(drive))))==drive
    for t in (0.,.2,.23,.3,.5,.7,.8,1.):
        phase,voltage,f=drive.sample(t)
        assert phase==pytest.approx(drive.phase(t),abs=1e-12)
        assert voltage==pytest.approx(drive.amplitude(t),rel=1e-14)
        assert f==100.
    assert drive.amplitude(0.)==drive.amplitude(1.)==250.
    assert drive.gate(.2)==drive.gate(.8)==0.
    assert abs(drive.gate_derivative(.2))<1e-14
    assert abs(drive.gate_derivative(.8))<1e-14
    assert np.max(abs(drive.amplitude_derivative(np.array([.2,.8]))))<1e-10
    plateau=RFDrive(100.,250.,modulation_depth=.15,modulation_frequency_hz=7.,
                     modulation_phase_rad=drive.modulation_phase_rad-2*np.pi*7*.2)
    assert drive.sample(.45)[1]==pytest.approx(plateau.sample(.45)[1])


@pytest.mark.parametrize("mode",["am","power"])
def test_envelope_derivative_and_voltage_bound(mode):
    drive=AMPulseDrive(.2,5.,.2,.1,.4,mode=mode)
    for t in (.15,.23,.35,.74,.85):
        h=1e-7
        derivative=(drive.amplitude(t+h)-drive.amplitude(t-h))/(2*h)
        assert drive.amplitude_derivative(t)==pytest.approx(derivative,rel=2e-7,abs=3e-6)
    voltage=drive.amplitude(np.linspace(0.,1.,1001))
    assert voltage.min()>=200.-1e-12 and voltage.max()<=300.+1e-12


def test_power_control_matches_phase_average_not_instantaneous_voltage():
    drive=AMPulseDrive(.2,5.,.2,.1,.4)
    power=replace(drive,mode="power")
    phases=np.arange(64)*2*np.pi/64
    for t in (.23,.4,.74):
        mean=np.mean([replace(drive,modulation_phase_rad=float(p)).amplitude(t)**2 for p in phases])
        assert mean==pytest.approx(power.amplitude(t)**2,rel=2e-15)


@pytest.mark.parametrize("power",[6,10])
def test_radial_calibration_has_unit_period_and_conserves_unmodulated_energy(power):
    from scipy.signal import find_peaks
    drive=AMPulseDrive(0.,2.,1.,.5,4.,frequency_hz=100.)
    result=radial_power_response(drive,power,1.,np.linspace(0.,4.,1601))
    peaks=find_peaks(result["position_r0"],distance=300)[0]
    assert len(peaks)>=3
    assert np.allclose(np.diff(result["time_s"][peaks]),1.,atol=.0026)
    assert np.ptp(result["unmodulated_energy_ratio"])<1e-9


def test_finite_AM_full_RF_restart_keeps_absolute_phase():
    q=np.zeros(5,complex);q[4]=.3
    base=DimensionlessRFModel(q,1j*q,.04,name="analytic")
    drive=AMPulseDrive(.12,2.3,.1,.1,.25,frequency_hz=10.)
    model=ControlledRFModel(base,drive,10.,250.)
    initial=[.5,.1,0.,.01]
    settings=dict(rtol=2e-12,atol=2e-14,steps_per_fast_cycle=128)
    whole=integrate_control_trace_segment(model,initial,0.,8.,**settings)
    first=integrate_control_trace_segment(model,initial,0.,3.17,**settings)
    last=integrate_control_trace_segment(model,first.states[-1],3.17,8.,**settings)
    assert whole.status==last.status=="retained"
    assert np.max(abs(whole.states[-1]-last.states[-1]))<2e-10
