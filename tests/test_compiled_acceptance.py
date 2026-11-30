from pathlib import Path
import numpy as np
import pytest
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel,integrate_segment
from three_phase_trap.compiled_acceptance import compiled_segment,compiled_rhs,ROOT

pytestmark=pytest.mark.skipif(not (ROOT/'outputs/article_control_study/v6/build/dop853_n48.dll').exists(),reason='build compiled acceptance backend first')

def test_sinusoidal_force_first_exit_before_reentry():
    # Exact x(tau)=-0.6(1-cos(tau)); leaves and returns within one RF cycle.
    model=DimensionlessRFModel(np.array([0,1],complex),np.zeros(2,complex),.6)
    result,_=compiled_segment(model,np.zeros(4),0,1,max_step_rf=1)
    expected=np.arccos(1-1/.6)/(2*np.pi)
    assert result.status=='escaped'
    assert result.escape_period==pytest.approx(expected,abs=2e-10)
    np.testing.assert_allclose(result.final_state[:2],[-1,0],atol=2e-11)

def test_free_flight_boundary_and_stationary_interior():
    model=DimensionlessRFModel(np.zeros(2,complex),np.zeros(2,complex),0,aperture_rho=.7)
    result,_=compiled_segment(model,[.1,0,.02,0],7.25,20)
    assert result.escape_period==pytest.approx(7.25+.6/.02/(2*np.pi),abs=2e-12)
    initial,_=compiled_segment(model,[.7,0,-.01,0],0,1)
    assert initial.status=='escaped' and initial.reached_period==0
    retained,_=compiled_segment(model,[.2,.1,0,0],0,2)
    assert retained.status=='retained'
    np.testing.assert_array_equal(retained.final_state,[.2,.1,0,0])

def test_full_harmonics_and_fractional_clock_restart():
    c=np.zeros(49,complex);s=c.copy();c[4]=.5+.1j;s[4]=-.5j;c[8]=.02j;s[12]=.01
    model=DimensionlessRFModel(c,s,.004,phase_rad=.37)
    state=np.array([.3,.1,-.002,.003])
    np.testing.assert_allclose(compiled_rhs(model,state,231.45),model.rhs(231.45,state),atol=1e-15)
    first,_=compiled_segment(model,state,17.125,21.375)
    second,_=compiled_segment(model,first.final_state,21.375,30.125)
    reference=integrate_segment(model,state,17.125,30.125)
    assert second.status==reference.status=='retained'
    np.testing.assert_allclose(second.final_state,reference.final_state,atol=2e-11,rtol=2e-10)

@pytest.mark.parametrize('state,start,end', [([0,0,0],0,1),([np.nan,0,0,0],0,1),([0,0,0,0],1,1)])
def test_invalid_initial_data_are_not_reported_as_retention(state,start,end):
    model=DimensionlessRFModel(np.zeros(2,complex),np.zeros(2,complex),0)
    with pytest.raises(ValueError):compiled_segment(model,state,start,end)
