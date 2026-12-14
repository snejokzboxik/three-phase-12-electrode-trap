"""RF event/restart controls independent of the two-mode ensemble's outcome."""
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.optimize import brentq

from three_phase_trap.counterrotating import ideal_model
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
from three_phase_trap.compiled_acceptance import compiled_segment

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/pra_counterrotating_multipoles"))
from reference_rf import reference_segment
import run_pilot


def test_hidden_outward_crossing_with_both_accepted_step_ends_inside():
    epsilon,g=1e-6,.1
    v=2*math.sqrt(g*epsilon)
    state=[1-epsilon,0.,v,0.]
    model=DimensionlessRFModel(np.array([0,1],complex),np.zeros(2,complex),g)
    root=brentq(lambda tau:1-epsilon+v*tau+g*(math.cos(tau)-1)-1,0.,v/g,xtol=5e-15)/(2*math.pi)
    result,stats=compiled_segment(model,state,0.,.1,max_step_rf=1/16)
    assert result.status=="escaped" and stats["hidden_exit"]
    assert result.escape_period==pytest.approx(root,abs=2e-9)
    independent=reference_segment(model,state,0.,.1)
    assert independent["status"]=="escaped"
    assert independent["first_exit_RF"]==pytest.approx(root,abs=2e-9)


def test_32_exact_free_flights_and_initial_exit():
    rng=np.random.default_rng(20261205)
    model=DimensionlessRFModel(np.zeros(2,complex),np.zeros(2,complex),0.)
    for _ in range(32):
        x=rng.normal(size=2);x*=rng.uniform(.1,.8)/np.linalg.norm(x)
        v=rng.normal(size=2);v*=rng.uniform(.02,.12)/np.linalg.norm(v)
        expected=(-np.dot(x,v)+math.sqrt(np.dot(x,v)**2+np.dot(v,v)*(1-np.dot(x,x))))/np.dot(v,v)/(2*math.pi)
        state=np.r_[x,v]
        result,_=compiled_segment(model,state,7.25,7.25+expected+.1,max_step_rf=1/16)
        assert result.status=="escaped"
        assert result.escape_period==pytest.approx(7.25+expected,abs=5e-11)
        assert np.linalg.norm(result.final_state[:2])==pytest.approx(1.,abs=2e-12)
    result,_=compiled_segment(model,[1.001,0.,-.1,0.],0.,1.)
    assert result.status=="escaped" and result.escape_period==0.


def test_fractional_clock_restart_and_independent_reference():
    model=ideal_model(4,8,.65892,.020672421867225108,phase_rad=.37)
    state=np.array([.3,.2,-.002,.003])
    first,_=compiled_segment(model,state,17.125,18.375,max_step_rf=1/16)
    second,_=compiled_segment(model,first.final_state,18.375,20.875,max_step_rf=1/16)
    whole,_=compiled_segment(model,state,17.125,20.875,max_step_rf=1/16)
    independent=reference_segment(model,state,17.125,20.875)
    assert second.status==whole.status==independent["status"]=="retained"
    np.testing.assert_allclose(second.final_state,whole.final_state,rtol=0,atol=2e-10)
    np.testing.assert_allclose(second.final_state,independent["final_state"],rtol=0,atol=2e-10)


def test_runner_preserves_absorbing_exit_and_rejects_changed_config(tmp_path,monkeypatch):
    model=DimensionlessRFModel(np.zeros(2,complex),np.zeros(2,complex),0.)
    cfg=dict(horizon_RF=1.,field_sha256="test_free_flight",rtol=2e-10,atol=2e-12,
             max_step_RF=1/16,segment_endpoints_RF=[.25,.5,1.])
    start=dict(id=0,replicate=0,seed=1,lab_x=.2,lab_y=0.,lab_vx_tau=.2,lab_vy_tau=0.)
    first=run_pilot.run_job(tmp_path,"test",cfg,model,start)
    assert first["status"]=="escaped" and first["complete"]
    expected=.8/.2/(2*math.pi)
    assert first["first_exit_RF"]==pytest.approx(expected,abs=1e-11)
    before=(tmp_path/"outcomes/0000.json").read_bytes()
    def forbidden(*args,**kwargs):
        raise AssertionError("Absorbed trajectory was reinjected")
    monkeypatch.setattr(run_pilot,"compiled_segment",forbidden)
    again=run_pilot.run_job(tmp_path,"test",cfg,model,start)
    assert again==first and (tmp_path/"outcomes/0000.json").read_bytes()==before
    with pytest.raises(RuntimeError,match="mismatch"):
        run_pilot.run_job(tmp_path,"test",dict(cfg,atol=1e-12),model,start)


def test_runner_initial_outside_is_an_exit_at_zero(tmp_path):
    model=DimensionlessRFModel(np.zeros(2,complex),np.zeros(2,complex),0.)
    cfg=dict(horizon_RF=1.,field_sha256="test_free_flight",rtol=2e-10,atol=2e-12,
             max_step_RF=1/16,segment_endpoints_RF=[1.])
    start=dict(id=0,replicate=0,seed=1,lab_x=1.001,lab_y=0.,lab_vx_tau=-.1,lab_vy_tau=0.)
    row=run_pilot.run_job(tmp_path,"test",cfg,model,start)
    assert row["status"]=="initial_exit" and row["first_exit_RF"]==0. and row["nfev"]==0
