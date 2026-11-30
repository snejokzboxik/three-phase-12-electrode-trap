"""Candidate slow dynamics through first parameter-derivative order.

All units SI. A is vector potential per unit mass. This truncation is tested
against RF dynamics; it is not an exact Hamiltonian or an all-order average.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class CompensatedSchedule:
    initial_frequency_hz: float
    legs: tuple = ()  # (start seconds, duration seconds, final Hz)
    phase_rad: float = 0.
    reference_frequency_hz: float = 100000.
    reference_voltage_v: float = 250.

    def __post_init__(self):
        if not np.all(np.isfinite([self.initial_frequency_hz,self.phase_rad,
                                   self.reference_frequency_hz,self.reference_voltage_v])):
            raise ValueError("nonfinite schedule")
        if min(self.initial_frequency_hz,self.reference_frequency_hz,self.reference_voltage_v)<=0:
            raise ValueError("positive frequency/voltage required")
        end=0.
        for start,duration,final in self.legs:
            if not np.all(np.isfinite([start,duration,final])) or start<end or duration<=0 or final<=0:
                raise ValueError("ordered nonoverlapping positive ramps required")
            end=start+duration

    @property
    def frequency_hz(self):
        return self.initial_frequency_hz

    @property
    def end_frequency_hz(self):
        return self.legs[-1][2] if self.legs else self.frequency_hz

    @property
    def max_fast_frequency_hz(self):
        return max([self.frequency_hz]+[leg[2] for leg in self.legs])

    @property
    def ramp_duration_s(self):
        return min(leg[1] for leg in self.legs) if self.legs else 1.

    @property
    def final_amplitude_ratio(self):
        return self.end_frequency_hz/self.frequency_hz

    def values(self,time):
        t=np.asarray(time,float)
        if not np.all(np.isfinite(t)):
            raise ValueError("finite time required")
        f=np.full(t.shape,self.frequency_hz)
        fdot=np.zeros(t.shape)
        cycles=self.frequency_hz*t
        previous=self.frequency_hz
        for start,duration,final in self.legs:
            s=np.clip((t-start)/duration,0.,1.)
            delta=final-previous
            f=f+delta*s*s*(3-2*s)
            fdot=fdot+delta*(6*s-6*s*s)/duration*((t>start)&(t<start+duration))
            cycles=cycles+delta*(duration*(s**3-s**4/2)+np.maximum(t-start-duration,0.))
            previous=final
        return f,fdot,self.phase_rad+2*np.pi*cycles

    def sample(self,t):
        # Scalar hot path used by the full-RF adapter.
        if not math.isfinite(t):
            raise ValueError("finite time required")
        f,cycles,previous=self.frequency_hz,self.frequency_hz*t,self.frequency_hz
        for start,duration,final in self.legs:
            s=min(1.,max(0.,(t-start)/duration))
            delta=final-previous
            f+=delta*s*s*(3-2*s)
            cycles+=delta*(duration*(s**3-s**4/2)+max(t-start-duration,0.))
            previous=final
        return self.phase_rad+2*math.pi*cycles,self.reference_voltage_v*f/self.reference_frequency_hz,f

    def frequency(self,t):
        return self.values(t)[0]

    def phase(self,t):
        return self.values(t)[2]

    def amplitude(self,t):
        return self.reference_voltage_v*self.frequency(t)/self.reference_frequency_hz


@dataclass
class ChirpedAveragedModel:
    quadratures: object  # unit-voltage HarmonicQuadratures
    charge: float
    mass: float
    drive: CompensatedSchedule
    mode: str = "inductive"

    def __post_init__(self):
        if self.mode not in ("pseudo","frozen","inductive") or self.mass<=0:
            raise ValueError("invalid slow model")

    def geometric_terms(self,position):
        ec,es=self.quadratures.field_quadratures(position)
        jc,js=self.quadratures.jacobian_quadratures(position)
        vector=jc@es-js@ec
        commutator=jc@js-js@jc
        return vector,commutator

    def vector_potential(self,position,time):
        _,voltage,f=self.drive.sample(time)
        vector,_=self.geometric_terms(position)
        return (self.charge*voltage/self.mass)**2/(2*(2*np.pi*f)**3)*vector

    def acceleration(self,position,velocity,time):
        _,voltage,f=self.drive.sample(time)
        omega=2*np.pi*f
        acceleration=self.quadratures.force(position,self.charge,self.mass,omega)*voltage**2/self.mass
        if self.mode=="pseudo":
            return acceleration
        vector,commutator=self.geometric_terms(position)
        coefficient=(self.charge*voltage/self.mass)**2/omega**3
        acceleration=acceleration-coefficient*(commutator@velocity)
        if self.mode=="inductive":
            # U/f is constant: d ln(U^2/Omega^3)/dt = -fdot/f.
            frequency,fdot,_=self.drive.values(time)
            acceleration=acceleration+coefficient*.5*float(fdot/frequency)*vector
        return acceleration


def integrate_chirped_averaged(model,initial,time,reference_period,*,max_step_fraction=1/100):
    time=np.asarray(time,float)
    if time.ndim!=1 or len(time)<2 or np.any(np.diff(time)<=0) or reference_period<=0:
        raise ValueError("ordered time and positive slow scale required")
    length=.008
    units=np.array([length,length,length/reference_period,length/reference_period])
    def rhs(s,y):
        state=y*units
        a=model.acceleration(state[:2],state[2:],s*reference_period)
        return np.r_[y[2:],a*reference_period**2/length]
    solution=solve_ivp(rhs,(time[0]/reference_period,time[-1]/reference_period),np.asarray(initial)/units,
        t_eval=time/reference_period,method="DOP853",rtol=2e-11,atol=2e-13,max_step=max_step_fraction)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T*units
