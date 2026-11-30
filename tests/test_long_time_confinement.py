"""Independent clock/event and censoring checks for the revised study."""
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_long_time_confinement import indicator,stats
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
from three_phase_trap.compiled_acceptance import compiled_segment

def test_absorbing_first_exit_and_right_censoring():
    escaped=dict(status='escaped',escape_RF=3001.25,reached_RF=3001.25)
    assert [indicator(escaped,N) for N in [1000,3000,10000,100000]]==[1,1,0,0]
    with pytest.raises(RuntimeError,match='Censor'):
        indicator(dict(status='retained',escape_RF=None,reached_RF=30000),100000)
    with pytest.raises(RuntimeError,match='Unresolved'):
        indicator(dict(status='numerical_error'),100000)

def test_intervals_use_independent_scrambles_not_bernoulli_trials():
    # Every scramble has the same acceptance despite nontrivial within-net
    # variation; the between-scramble variance of this estimate is zero.
    result=stats([.5]*8)
    assert result['ci_low']==result['ci_high']==.5

@pytest.mark.skipif(not (ROOT/'outputs/article_control_study/v6/build/dop853_n48.dll').exists(),reason='compiled backend unavailable')
def test_rf_clock_after_one_hundred_thousand_periods():
    # Exact bounded driven flight x=k cos(tau+phi), v=-k sin(tau+phi).
    k=.1;phi=.31;model=DimensionlessRFModel(np.array([0,1],complex),np.zeros(2,complex),k,phase_rad=phi)
    start=100000.125;cut=100002.37;end=100005.815
    initial=[k*np.cos(2*np.pi*start+phi),0,-k*np.sin(2*np.pi*start+phi),0]
    first,_=compiled_segment(model,initial,start,cut,max_step_rf=1/16)
    last,_=compiled_segment(model,first.final_state,cut,end,max_step_rf=1/16)
    expected=[k*np.cos(2*np.pi*end+phi),0,-k*np.sin(2*np.pi*end+phi),0]
    assert last.status=='retained'
    np.testing.assert_allclose(last.final_state,expected,atol=3e-9,rtol=0)
