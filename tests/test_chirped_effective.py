import numpy as np
import pytest
from three_phase_trap.chirped_effective import CompensatedSchedule,ChirpedAveragedModel,integrate_chirped_averaged
from three_phase_trap.rf_control import RFDrive
from three_phase_trap.rf_reconstruction import HarmonicQuadratures


def field():
    c=np.zeros(5,complex);s=c.copy()
    c[4]=1j;s[4]=1.
    return HarmonicQuadratures(c,s,1.)


def test_schedule_matches_integrated_single_ramp_and_continuous_cycle():
    schedule=CompensatedSchedule(100.,((.1,.2,80.),(.4,.3,100.)),.37,100.,2.)
    first=RFDrive(100.,2.,80.,.1,.2,voltage_frequency_power=1,phase_rad=.37)
    t=np.linspace(0.,.39,101)
    assert np.max(abs(schedule.phase(t)-first.phase(t)))<2e-13
    assert np.max(abs(schedule.amplitude(t)-first.amplitude(t)))<2e-15
    for t in (.1,.3,.4,.7):
        assert abs(schedule.phase(t+1e-9)-schedule.phase(t-1e-9))<2e-6
    for t in (.05,.15,.35,.55,.8):
        phase,u,f=schedule.sample(t)
        assert phase==pytest.approx(schedule.phase(t),rel=1e-14)
        assert u/f==pytest.approx(.02)
        eps=1e-6
        assert (schedule.phase(t+eps)-schedule.phase(t-eps))/(4*np.pi*eps)==pytest.approx(f,rel=2e-9)
    assert schedule.frequency(.8)==pytest.approx(100.)
    assert schedule.final_amplitude_ratio==1.


def test_vector_potential_curl_matches_gyroscopic_force():
    model=ChirpedAveragedModel(field(),.03,1.,CompensatedSchedule(1.,(),0.,1.,2.))
    r=np.array([.4,.23]);v=np.array([.12,-.07]);eps=1e-6
    dx=(model.vector_potential(r+[eps,0],0)-model.vector_potential(r-[eps,0],0))/(2*eps)
    dy=(model.vector_potential(r+[0,eps],0)-model.vector_potential(r-[0,eps],0))/(2*eps)
    curl=dx[1]-dy[0]
    pseudo=ChirpedAveragedModel(field(),.03,1.,model.drive,"pseudo")
    magnetic=model.acceleration(r,v,0)-pseudo.acceleration(r,v,0)
    assert np.allclose(magnetic,-curl*np.array([-v[1],v[0]]),rtol=2e-10,atol=1e-15)
    assert np.dot(magnetic,v)==pytest.approx(0.,abs=1e-16)


def test_time_derivative_force_and_canonical_angular_momentum():
    drive=CompensatedSchedule(1.,((.3,1.,.8),),0.,1.,2.)
    model=ChirpedAveragedModel(field(),.3,1.,drive)
    frozen=ChirpedAveragedModel(field(),.3,1.,drive,"frozen")
    r=np.array([.7,.2]);v=np.array([.1,-.2]);t=.7;eps=1e-6
    adot=(model.vector_potential(r,t+eps)-model.vector_potential(r,t-eps))/(2*eps)
    assert np.allclose(model.acceleration(r,v,t)-frozen.acceleration(r,v,t),-adot,rtol=3e-9,atol=1e-14)
    time=np.linspace(0.,2.,401)
    y=integrate_chirped_averaged(model,[.7,.2,0.,0.],time,1.)
    angular=y[:,0]*y[:,3]-y[:,1]*y[:,2]
    avec=np.array([model.vector_potential(p,t) for p,t in zip(y[:,:2],time)])
    canonical=angular+y[:,0]*avec[:,1]-y[:,1]*avec[:,0]
    assert np.ptp(canonical)<1e-11
    # Removing the parameter-derivative force breaks this invariant.
    yf=integrate_chirped_averaged(frozen,[.7,.2,0.,0.],time,1.)
    af=np.array([model.vector_potential(p,t) for p,t in zip(yf[:,:2],time)])
    pf=yf[:,0]*yf[:,3]-yf[:,1]*yf[:,2]+yf[:,0]*af[:,1]-yf[:,1]*af[:,0]
    assert np.ptp(pf)>1e-5


def test_constant_limit_and_reversed_helicity():
    plus=ChirpedAveragedModel(field(),.1,1.,CompensatedSchedule(1.,(),0.,1.,2.))
    q=field();q.cosine=-q.cosine
    minus=ChirpedAveragedModel(q,.1,1.,plus.drive)
    point=np.array([.6,.2]);velocity=np.array([.1,.3])
    p0=plus.acceleration(point,np.zeros(2),0)
    assert np.allclose(plus.acceleration(point,velocity,0)-p0,-(minus.acceleration(point,velocity,0)-p0))
    frozen=ChirpedAveragedModel(field(),.1,1.,plus.drive,"frozen")
    assert np.array_equal(plus.acceleration(point,velocity,0),frozen.acceleration(point,velocity,0))


def test_octupole_coefficient_matches_independent_stationary_formula():
    from three_phase_trap.effective_reconstruction_v1 import octupole_gamma
    drive=CompensatedSchedule(1.,(),0.,1.,2.)
    model=ChirpedAveragedModel(field(),.1,1.,drive)
    point=np.array([.6,.2]);v=np.array([.1,.3])
    gyro=model.acceleration(point,v,0)-model.acceleration(point,np.zeros(2),0)
    gamma_mm=octupole_gamma(.1,1.,2.,2*np.pi)
    expected=gamma_mm*(np.linalg.norm(point)/.001)**4*np.array([-v[1],v[0]])
    assert np.allclose(gyro,expected,rtol=1e-13,atol=1e-15)


@pytest.mark.parametrize("mode",["pseudo","frozen","inductive"])
def test_cached_scalar_force_preserves_all_harmonics(mode):
    from three_phase_trap.chirped_effective_fast import CachedChirpedModel
    random=np.random.default_rng(813)
    q=HarmonicQuadratures(random.normal(size=19)+1j*random.normal(size=19),
                          random.normal(size=19)+1j*random.normal(size=19),1.3)
    drive=CompensatedSchedule(1.,((.2,.4,.8),(.8,.3,1.)),0.,1.,2.)
    reference=ChirpedAveragedModel(q,.1,1.,drive,mode)
    cached=CachedChirpedModel(q,.1,1.,drive,mode)
    for t in (0.,.25,.5,.7,.9,1.2):
        position=random.uniform(-.5,.5,2);velocity=random.uniform(-.2,.2,2)
        assert np.allclose(cached.acceleration(position,velocity,t),reference.acceleration(position,velocity,t),rtol=3e-14,atol=1e-15)
        assert np.allclose(cached.vector_potential(position,t),reference.vector_potential(position,t),rtol=3e-14,atol=1e-15)
