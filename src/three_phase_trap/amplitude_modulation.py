"""Finite AM pulses and a calibrated radial-power response model, SI inputs."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import beta


@dataclass(frozen=True)
class AMPulseDrive:
    modulation_depth: float
    modulation_frequency_hz: float
    pulse_start_s: float
    rise_duration_s: float
    plateau_duration_s: float
    modulation_phase_rad: float = -math.pi/2
    mode: str = "am"
    frequency_hz: float = 100000.
    voltage_v: float = 250.
    phase_rad: float = 0.

    def __post_init__(self):
        numbers=[self.modulation_depth,self.modulation_frequency_hz,self.pulse_start_s,
                 self.rise_duration_s,self.plateau_duration_s,self.modulation_phase_rad,
                 self.frequency_hz,self.voltage_v,self.phase_rad]
        if not np.all(np.isfinite(numbers)) or not 0<=self.modulation_depth<1:
            raise ValueError("finite parameters and modulation depth in [0,1) required")
        if min(self.frequency_hz,self.voltage_v,self.rise_duration_s)<=0 or min(self.modulation_frequency_hz,self.pulse_start_s,self.plateau_duration_s)<0:
            raise ValueError("invalid pulse times/frequencies/voltage")
        if self.mode not in ("am","power") or (self.modulation_depth and self.mode=="am" and not self.modulation_frequency_hz):
            raise ValueError("invalid AM mode/frequency")

    @property
    def pulse_end_s(self):
        return self.pulse_start_s+2*self.rise_duration_s+self.plateau_duration_s

    @property
    def end_frequency_hz(self):
        return self.frequency_hz

    @property
    def final_amplitude_ratio(self):
        return 1.

    @property
    def ramp_duration_s(self):
        return self.rise_duration_s

    @property
    def max_fast_frequency_hz(self):
        # Resolution scale, not a strict band limit of a finite smooth gate.
        return self.frequency_hz+(self.modulation_frequency_hz+1/self.rise_duration_s if self.modulation_depth else 0.)

    def gate(self,time):
        t=np.asarray(time,float)
        if not np.all(np.isfinite(t)):
            raise ValueError("finite time required")
        u=np.clip((t-self.pulse_start_s)/self.rise_duration_s,0.,1.)
        v=np.clip((t-self.pulse_end_s+self.rise_duration_s)/self.rise_duration_s,0.,1.)
        return u*u*(3-2*u)-v*v*(3-2*v)

    def gate_derivative(self,time):
        t=np.asarray(time,float)
        u=np.clip((t-self.pulse_start_s)/self.rise_duration_s,0.,1.)
        v=np.clip((t-self.pulse_end_s+self.rise_duration_s)/self.rise_duration_s,0.,1.)
        return (6*u-6*u*u-6*v+6*v*v)/self.rise_duration_s

    def phase(self,time):
        t=np.asarray(time,float)
        if not np.all(np.isfinite(t)):
            raise ValueError("finite time required")
        return self.phase_rad+2*np.pi*self.frequency_hz*t

    def frequency(self,time):
        return np.full(np.asarray(time).shape,self.frequency_hz)

    def amplitude(self,time):
        g=self.gate(time)
        if self.mode=="power":
            return self.voltage_v*np.sqrt(1+.5*(self.modulation_depth*g)**2)
        angle=2*np.pi*self.modulation_frequency_hz*(np.asarray(time)-self.pulse_start_s)+self.modulation_phase_rad
        return self.voltage_v*(1+self.modulation_depth*g*np.cos(angle))

    def amplitude_derivative(self,time):
        g,dg=self.gate(time),self.gate_derivative(time)
        if self.mode=="power":
            return self.voltage_v*.5*self.modulation_depth**2*g*dg/np.sqrt(1+.5*(self.modulation_depth*g)**2)
        omega=2*np.pi*self.modulation_frequency_hz
        angle=omega*(np.asarray(time)-self.pulse_start_s)+self.modulation_phase_rad
        return self.voltage_v*self.modulation_depth*(dg*np.cos(angle)-g*omega*np.sin(angle))

    def sample(self,time):
        if not math.isfinite(time):
            raise ValueError("finite time required")
        u=min(1.,max(0.,(time-self.pulse_start_s)/self.rise_duration_s))
        v=min(1.,max(0.,(time-self.pulse_end_s+self.rise_duration_s)/self.rise_duration_s))
        g=u*u*(3-2*u)-v*v*(3-2*v)
        voltage=self.voltage_v*(math.sqrt(1+.5*(self.modulation_depth*g)**2) if self.mode=="power" else
            1+self.modulation_depth*g*math.cos(2*math.pi*self.modulation_frequency_hz*(time-self.pulse_start_s)+self.modulation_phase_rad))
        return self.phase_rad+2*math.pi*self.frequency_hz*time,voltage,self.frequency_hz


def radial_power_response(drive,power,period,time,*,max_step_fraction=1/160):
    """Signed 1D orbit, calibrated once to the measured unmodulated period.

    x=R/r0 and s=t/T. No AM endpoint data enter its force coefficient.
    Energy returned is measured in the unmodulated radial potential.
    """
    time=np.asarray(time,float)
    if power<=2 or period<=0 or time.ndim!=1 or len(time)<2 or time[0]!=0 or np.any(np.diff(time)<=0):
        raise ValueError("power>2, positive period and ordered time from zero required")
    coefficient=8*beta(1/power,.5)**2/power
    def rhs(s,state):
        voltage=drive.sample(s*period)[1]/drive.voltage_v
        return [state[1],-coefficient*voltage**2*abs(state[0])**(power-2)*state[0]]
    solution=solve_ivp(rhs,(0.,time[-1]/period),[1.,0.],t_eval=time/period,
        method="DOP853",rtol=2e-11,atol=2e-13,max_step=min(max_step_fraction,1/(80*max(1.,drive.modulation_frequency_hz*period))))
    if not solution.success:
        raise RuntimeError(solution.message)
    x,v=solution.y
    energy_ratio=(.5*v*v+coefficient/power*abs(x)**power)/(coefficient/power)
    return {"time_s":time,"position_r0":x,"velocity_r0_per_T":v,"unmodulated_energy_ratio":energy_ratio}
