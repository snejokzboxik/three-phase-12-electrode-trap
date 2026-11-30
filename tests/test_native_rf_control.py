import numpy as np
import pytest
from scipy.integrate import solve_ivp

from test_direct_fem import analytic_field
from three_phase_trap.rf_control import RFDrive
from three_phase_trap.native_rf_control import integrate_native_control,amplitude_derivative
from three_phase_trap.direct_fem_dynamics import integrate_native


@pytest.mark.parametrize("power",[0,1,2])
def test_analytic_envelope_derivative_includes_compensation_and_modulation(power):
    drive=RFDrive(1.,2.,1.4,.2,.6,final_amplitude_ratio=.8,voltage_frequency_power=power,
                  modulation_depth=.1,modulation_frequency_hz=.7)
    for t in (.1,.35,.6,.9):
        eps=1e-6
        expected=(drive.amplitude(t+eps)-drive.amplitude(t-eps))/(2*eps)
        assert amplitude_derivative(drive,t)==pytest.approx(expected,rel=2e-8,abs=1e-9)


def test_controlled_native_constant_limit_matches_legacy_audited_kernel():
    field=analytic_field()
    initial=np.array([-.3,.13,.4,-.05])
    phase=.42
    old=integrate_native(field,initial,.012,1.,1.,phase,.1,1.6,
                         steps_per_period=64,rtol=2e-11,atol=2e-13,samples_per_period=32,radius=.9)
    new=integrate_native_control(field,initial,.01,1.,RFDrive(1.,1.2,phase_rad=phase),.1,1.6,
                                rtol=2e-11,atol=2e-13,sample_frequency_hz=1.,radius=.9)
    assert np.allclose(old.run.time,new.run.time,rtol=0,atol=2e-15)
    assert np.max(abs(old.run.states-new.run.states))<2e-11
    assert new.diagnostics["position_nudges"]==new.diagnostics["velocity_nudges"]==0
    assert new.diagnostics["crossings"]>0


def test_native_chirp_matches_independent_analytic_force_across_cells():
    field=analytic_field()
    drive=RFDrive(1.,1.,1.4,.2,.6,voltage_frequency_power=1,phase_rad=.37)
    initial=np.array([-.3,.13,.4,-.05])
    result=integrate_native_control(field,initial,.01,1.,drive,.1,1.6,sample_frequency_hz=1.,radius=.9)
    def rhs(t,y):
        z=y[0]-1j*y[1]
        gradient=np.array([4*z**3,-4j*z**3])
        force=-.01*drive.amplitude(t)*np.imag(gradient*np.exp(1j*drive.phase(t)))
        return np.r_[y[2:],force]
    reference=solve_ivp(rhs,(.1,1.6),initial,method="DOP853",rtol=3e-13,atol=2e-15,
                        max_step=.003,t_eval=result.run.time)
    assert reference.success
    assert np.max(abs(result.run.states-reference.y.T))<2e-10
    assert result.diagnostics["crossings"]>0
    first=integrate_native_control(field,initial,.01,1.,drive,.1,.7,sample_frequency_hz=1.,radius=.9)
    second=integrate_native_control(field,first.run.states[-1],.01,1.,drive,.7,1.6,
                                    sample_frequency_hz=1.,radius=.9)
    assert np.max(abs(second.run.states[-1]-result.run.states[-1]))<2e-10


def test_abc_acb_quadratures_match_spatial_reflection(monkeypatch):
    # Independent reflection identity of the symmetric electrode geometry.
    # The main study uses the SAME launch angle, not reflected trajectories.
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from run_article_control_stage3 import quadratures
    plus,_=quadratures("R_plus",50)
    minus,_=quadratures("R_minus",50)
    angles=np.arange(37)*2*np.pi/37+.123
    points=.005*np.column_stack((np.cos(angles),np.sin(angles)))
    reflection=np.array([1.,-1.])
    for phase in (0.,.37,np.pi/2):
        expected=plus.field(points*reflection,phase)*reflection
        actual=minus.field(points,phase)
        assert np.linalg.norm(actual-expected)/np.linalg.norm(expected)<1e-7


def test_dense_geometry_check_accounts_for_global_clock_rounding():
    field=analytic_field()
    initial=np.array([-.3,.13,.4,-.05])
    start=10000.
    result=integrate_native_control(field,initial,.01,1.,RFDrive(1.,1.,phase_rad=.37),
                                    start,start+.03125,sample_frequency_hz=32.,radius=.9)
    local=integrate_native_control(field,initial,.01,1.,RFDrive(1.,1.,phase_rad=.37),
                                   0.,.03125,sample_frequency_hz=32.,radius=.9)
    assert np.max(abs(result.run.states[-1]-local.run.states[-1]))<2e-10
    assert result.diagnostics['maximum_conversion_residual']>256*np.finfo(float).eps
    assert result.diagnostics['maximum_conversion_residual']<result.diagnostics['maximum_clock_aware_barycentric_tolerance']
    assert result.diagnostics['position_nudges']==result.diagnostics['velocity_nudges']==0
