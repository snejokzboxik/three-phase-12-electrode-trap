"""Physical RF envelopes and chirps on the fixed time scale of V12.

The independent variable remains tau_ref = 2*pi*f_ref*t throughout a run.
It is never replaced by instantaneous RF phase. Thus no time-coordinate
term is dropped when frequency changes, and restarts retain absolute phase.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from .dimensionless_dynamics_v12 import (
    DimensionlessRFModel, SegmentResult, integrate_segment,
)


@dataclass(frozen=True)
class RFDrive:
    """One common drive for all electrode groups, in seconds, Hz and volts.

    ``voltage_frequency_power`` is 0 for fixed voltage, 1 for fixed leading
    pseudopotential, or 2 for stationary dimensionless similarity. A further
    amplitude ramp and sinusoidal amplitude modulation may be applied.
    Frequency is constant before/after the ramp; its integral is continuous.
    """

    frequency_hz: float
    voltage_v: float
    final_frequency_hz: float | None = None
    ramp_start_s: float = 0.0
    ramp_duration_s: float = 1.0
    shape: Literal["linear", "smoothstep"] = "smoothstep"
    final_amplitude_ratio: float = 1.0
    voltage_frequency_power: int = 0
    phase_rad: float = 0.0
    modulation_depth: float = 0.0
    modulation_frequency_hz: float = 0.0
    modulation_phase_rad: float = 0.0

    def __post_init__(self) -> None:
        values = (self.frequency_hz, self.voltage_v, self.end_frequency_hz,
                  self.ramp_start_s, self.ramp_duration_s, self.final_amplitude_ratio,
                  self.phase_rad, self.modulation_depth, self.modulation_frequency_hz,
                  self.modulation_phase_rad)
        if not np.all(np.isfinite(values)):
            raise ValueError("drive parameters must be finite")
        if min(self.frequency_hz, self.end_frequency_hz, self.voltage_v,
               self.ramp_duration_s, self.final_amplitude_ratio) <= 0:
            raise ValueError("frequency, voltage, ramp duration and amplitude ratio must be positive")
        if self.ramp_start_s < 0 or self.modulation_frequency_hz < 0:
            raise ValueError("ramp start and modulation frequency must be nonnegative")
        if not 0 <= self.modulation_depth < 1:
            raise ValueError("modulation depth must lie in [0, 1)")
        if self.modulation_depth and self.modulation_frequency_hz == 0:
            raise ValueError("nonzero modulation requires a positive modulation frequency")
        if self.shape not in ("linear", "smoothstep"):
            raise ValueError("unknown ramp shape")
        if self.voltage_frequency_power not in (0, 1, 2):
            raise ValueError("voltage_frequency_power must be 0, 1 or 2")

    @property
    def end_frequency_hz(self) -> float:
        return self.frequency_hz if self.final_frequency_hz is None else self.final_frequency_hz

    def _ramp(self, time_s):
        time = np.asarray(time_s, dtype=float)
        if not np.all(np.isfinite(time)):
            raise ValueError("time must be finite")
        fraction = np.clip((time - self.ramp_start_s) / self.ramp_duration_s, 0, 1)
        blend = fraction if self.shape == "linear" else fraction**2 * (3 - 2*fraction)
        return time, fraction, blend

    def frequency(self, time_s):
        _, _, blend = self._ramp(time_s)
        return self.frequency_hz + (self.end_frequency_hz - self.frequency_hz) * blend

    def phase(self, time_s):
        """Unwrapped phase, including the integrated pre-ramp and hold time."""
        time, fraction, _ = self._ramp(time_s)
        primitive = (fraction**2 / 2 if self.shape == "linear"
                     else fraction**3 - fraction**4 / 2)
        after = np.maximum(time - self.ramp_start_s - self.ramp_duration_s, 0)
        extra_cycles = (self.end_frequency_hz - self.frequency_hz) * (
            self.ramp_duration_s * primitive + after)
        return self.phase_rad + 2*math.pi*(self.frequency_hz*time + extra_cycles)

    def amplitude(self, time_s):
        time, _, blend = self._ramp(time_s)
        ratio = self.frequency(time) / self.frequency_hz
        envelope = 1 + (self.final_amplitude_ratio - 1) * blend
        modulation = 1 + self.modulation_depth * np.cos(
            2*math.pi*self.modulation_frequency_hz*time + self.modulation_phase_rad)
        return self.voltage_v * envelope * ratio**self.voltage_frequency_power * modulation

    def sample(self, time_s: float) -> tuple[float, float, float]:
        """Scalar phase, voltage and frequency for the integration hot path.

        Algebraically identical to the array methods; avoids repeated array
        allocation at every force evaluation. No field mode is discarded.
        """
        if not math.isfinite(time_s):
            raise ValueError("time must be finite")
        fraction = min(1., max(0., (time_s-self.ramp_start_s)/self.ramp_duration_s))
        if self.shape == "linear":
            blend, primitive = fraction, fraction*fraction/2
        else:
            blend = fraction*fraction*(3-2*fraction)
            primitive = fraction**3-fraction**4/2
        delta = self.end_frequency_hz-self.frequency_hz
        frequency = self.frequency_hz+delta*blend
        phase = self.phase_rad+2*math.pi*(self.frequency_hz*time_s+delta*(
            self.ramp_duration_s*primitive+max(0.,time_s-self.ramp_start_s-self.ramp_duration_s)))
        voltage = self.voltage_v*(1+(self.final_amplitude_ratio-1)*blend)*(frequency/self.frequency_hz)**self.voltage_frequency_power
        if self.modulation_depth:
            voltage *= 1+self.modulation_depth*math.cos(2*math.pi*self.modulation_frequency_hz*time_s+self.modulation_phase_rad)
        return phase, voltage, frequency

    def electrode_voltages(self, time_s, scheme: Literal["R", "S", "D"] = "R",
                           handedness: int = 1):
        """Return (..., 12) voltages; S is the sine quadrature of R (V12 B)."""
        if handedness not in (-1, 1):
            raise ValueError("handedness must be -1 or 1")
        phase = self.phase(time_s)[..., None]
        amplitude = self.amplitude(time_s)[..., None]
        offsets = -handedness * 2*math.pi*(np.arange(12) % 3)/3
        if scheme == "R":
            return amplitude * np.sin(phase + offsets)
        if scheme == "S":
            return amplitude * np.sin(phase) * np.cos(offsets)
        if scheme == "D":
            return amplitude * np.sin(phase) * (-1.0)**np.arange(12)
        raise ValueError("scheme must be R, S or D")

    @property
    def max_fast_frequency_hz(self) -> float:
        """Conservative carrier plus AM sideband bound for the step limit."""
        return max(self.frequency_hz, self.end_frequency_hz) + (
            self.modulation_frequency_hz if self.modulation_depth else 0.0)


@dataclass(frozen=True)
class ControlledRFModel:
    """Drive an existing V12 polynomial without altering its coefficients.

    Base coupling is q*U_ref/(m*Omega_ref**2*R**2). Reference frequency
    and voltage must describe those units; they need not equal the drive's
    initial settings. Base phase and drive phase are additive.
    """

    base: DimensionlessRFModel
    drive: RFDrive
    reference_frequency_hz: float
    reference_voltage_v: float

    def __post_init__(self) -> None:
        refs = (self.reference_frequency_hz, self.reference_voltage_v)
        if not np.all(np.isfinite(refs)) or min(refs) <= 0:
            raise ValueError("reference frequency and voltage must be positive and finite")

    @property
    def aperture_rho(self):
        return self.base.aperture_rho

    def physical_time(self, tau_ref):
        return tau_ref / (2*math.pi*self.reference_frequency_hz)

    def acceleration(self, rho_xy, tau_ref):
        time = self.physical_time(tau_ref)
        phase, voltage, _ = self.drive.sample(time)
        return -(self.base.coupling * voltage / self.reference_voltage_v
                 * self.base.gradient(rho_xy, phase))

    def rhs(self, tau_ref, state):
        query = np.asarray(state[:2], dtype=float)
        radius = np.linalg.norm(query)
        if radius > self.aperture_rho:
            query = query * (self.aperture_rho / radius)
        return np.r_[state[2:], self.acceleration(query, tau_ref)]

    def pseudopotential(self, rho_xy, tau_ref):
        """Frozen-parameter leading energy in fixed reference energy units.

        This diagnostic is not an exact invariant or a finite-rate chirp model.
        """
        time = self.physical_time(tau_ref)
        scale = (self.drive.amplitude(time) / self.reference_voltage_v
                 * self.reference_frequency_hz / self.drive.frequency(time))**2
        return float(scale * self.base.pseudopotential(rho_xy))


def integrate_control_segment(
    model: ControlledRFModel, initial_state, start_reference_period: float,
    end_reference_period: float, *, steps_per_fast_cycle: int = 64,
    rtol: float = 2e-10, atol: float = 2e-12, samples_per_reference_cycle: int = 8,
) -> SegmentResult:
    """Reuse the V12 first-exit solver on an absolute reference-time interval.

    Returned period fields count f_ref*t, not integrated instantaneous cycles.
    The step bound resolves the highest carrier/AM frequency and the ramp.
    """
    if not isinstance(steps_per_fast_cycle, int) or steps_per_fast_cycle < 16:
        raise ValueError("steps_per_fast_cycle must be an integer >= 16")
    step_ref = model.reference_frequency_hz / (
        steps_per_fast_cycle * model.drive.max_fast_frequency_hz)
    if (model.drive.end_frequency_hz != model.drive.frequency_hz
            or model.drive.final_amplitude_ratio != 1):
        step_ref = min(step_ref, model.drive.ramp_duration_s * model.reference_frequency_hz / 16)
    return integrate_segment(
        model, initial_state, start_reference_period, end_reference_period,
        rtol=rtol, atol=atol, max_step_rf=step_ref,
        samples_per_rf=samples_per_reference_cycle,
    )


@dataclass(frozen=True)
class ControlTrace:
    reference_cycles: np.ndarray
    states: np.ndarray
    status: str
    nfev: int
    sampled_max_radius_rho: float


def integrate_control_trace_segment(model: ControlledRFModel, initial_state,
                                    start_reference_period: float, end_reference_period: float,
                                    *, steps_per_fast_cycle: int = 64,
                                    samples_per_reference_cycle: int = 32,
                                    rtol: float = 2e-10, atol: float = 2e-12) -> ControlTrace:
    """Dense uniform-time samples for phase-aware analysis and checkpoints.

    The full first-exit event is unchanged. A failed solver raises, so the
    caller retains its last successful checkpoint rather than storing a false
    retention. Each trace includes its exact final state/event time.
    """
    state = np.asarray(initial_state,dtype=float)
    if state.shape != (4,) or not np.all(np.isfinite(state)):
        raise ValueError("initial state must be a finite four-vector")
    if (not np.all(np.isfinite([start_reference_period,end_reference_period,rtol,atol]))
            or end_reference_period <= start_reference_period or min(rtol,atol) <= 0):
        raise ValueError("invalid interval or tolerances")
    if (not isinstance(steps_per_fast_cycle,int) or steps_per_fast_cycle < 16
            or not isinstance(samples_per_reference_cycle,int) or samples_per_reference_cycle < 16):
        raise ValueError("step and sampling counts must be integers >= 16")
    if np.linalg.norm(state[:2]) >= model.aperture_rho:
        return ControlTrace(np.array([start_reference_period]),state[None,:],"escaped",0,float(np.linalg.norm(state[:2])))
    tau0, tau1 = 2*math.pi*start_reference_period,2*math.pi*end_reference_period
    max_step = 2*math.pi*model.reference_frequency_hz/(steps_per_fast_cycle*model.drive.max_fast_frequency_hz)
    if model.drive.end_frequency_hz != model.drive.frequency_hz or model.drive.final_amplitude_ratio != 1:
        max_step = min(max_step,2*math.pi*model.reference_frequency_hz*model.drive.ramp_duration_s/16)

    def event(t,y):
        return float(np.linalg.norm(y[:2])-model.aperture_rho)
    event.terminal,event.direction = True,1
    solution = solve_ivp(lambda t,y:model.rhs(tau0+t,y),(0,tau1-tau0),state,method="DOP853",
                         rtol=rtol,atol=atol,max_step=max_step,events=event,dense_output=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    escaped = bool(len(solution.t_events[0]))
    stop = start_reference_period+solution.t[-1]/(2*math.pi)
    count = max(2,int(math.ceil((stop-start_reference_period)*samples_per_reference_cycle))+1)
    cycles = np.linspace(start_reference_period,stop,count)
    states = solution.sol(2*math.pi*(cycles-start_reference_period)).T
    if not np.all(np.isfinite(states)):
        raise RuntimeError("non-finite trajectory")
    return ControlTrace(cycles,states,"escaped" if escaped else "retained",solution.nfev,
                        float(np.linalg.norm(states[:,:2],axis=1).max()))
