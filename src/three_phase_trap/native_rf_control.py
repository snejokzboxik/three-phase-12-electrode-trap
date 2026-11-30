"""Time-dependent drive with whole-step audited native P4 cell ownership.

Uses the same Bernstein geometry checks as direct_fem_dynamics. Historical
constant-frequency native kernels remain unchanged. Force is the within-cell
P4 gradient, never a harmonic fit or a recovered interelement gradient.
"""
from __future__ import annotations

import math
import time
import numpy as np
from scipy.integrate import DOP853

from .rf_control import RFDrive
from .direct_fem_dynamics import clock_membership_tolerance,local_field
from .audited_rf import (EPS,GeometryAuditError,BoundaryAmbiguity,AuditedRFRun,
                         dense_barycentric,bernstein_value,first_exit,membership_bound,split_bernstein)
from .pilot_dynamics import RFRun


def amplitude_derivative(drive: RFDrive,clock: float) -> float:
    """Analytic dU/dt, including ramp, compensation and optional AM."""
    raw = (clock-drive.ramp_start_s)/drive.ramp_duration_s
    s = min(1.,max(0.,raw))
    if drive.shape=="linear":
        h,dh = s,1/drive.ramp_duration_s if 0<raw<1 else 0.
    else:
        h = s*s*(3-2*s)
        dh = (6*s-6*s*s)/drive.ramp_duration_s if 0<raw<1 else 0.
    ratio = 1+(drive.end_frequency_hz/drive.frequency_hz-1)*h
    ratio_dot = (drive.end_frequency_hz/drive.frequency_hz-1)*dh
    envelope = 1+(drive.final_amplitude_ratio-1)*h
    envelope_dot = (drive.final_amplitude_ratio-1)*dh
    angle = 2*math.pi*drive.modulation_frequency_hz*clock+drive.modulation_phase_rad
    modulation = 1+drive.modulation_depth*math.cos(angle)
    modulation_dot = -drive.modulation_depth*2*math.pi*drive.modulation_frequency_hz*math.sin(angle)
    p = drive.voltage_frequency_power
    return drive.voltage_v*(envelope_dot*ratio**p*modulation+
            (envelope*p*ratio**(p-1)*ratio_dot*modulation if p else 0.)+
            envelope*ratio**p*modulation_dot)


def forward_cell_controlled(field,hint,state,clock,qm,drive,tolerance):
    queue,seen,viable,unresolved = [hint],set(),[],[]
    angle,voltage,frequency = drive.sample(clock)
    omega = 2*math.pi*frequency
    voltage_dot = amplitude_derivative(drive,clock)
    while queue:
        cell = int(queue.pop())
        if cell<0 or cell in seen:
            continue
        seen.add(cell)
        bary = field.gradient[cell]@(state[:2]-field.origin[cell]); bary[0]+=1
        if bary.min() < -tolerance:
            continue
        faces = np.flatnonzero(bary<=tolerance)
        queue.extend(int(field.neighbors[cell,face]) for face in faces)
        if not len(faces):
            return cell
        e,de,ec,es = local_field(field,cell,state,angle)
        jac = field.jacobian(state[0],state[1],angle,cell=cell)
        acceleration = qm*voltage*e
        jerk = qm*(voltage_dot*e+voltage*omega*de+voltage*jac@state[2:])
        scale = np.linalg.norm(ec)+np.linalg.norm(es)
        scales = (np.linalg.norm(state[2:]),abs(qm*voltage)*scale,
                  abs(qm)*((abs(voltage_dot)+voltage*omega)*scale+voltage*np.linalg.norm(jac)*np.linalg.norm(state[2:])))
        signs,undecided = [],False
        for face in faces:
            g = field.gradient[cell,face]
            found = False
            for derivative,normalizer in zip((state[2:],acceleration,jerk),scales):
                value = float(g@derivative)
                if abs(value)>128*EPS*np.linalg.norm(g)*normalizer:
                    signs.append(value);found=True;break
            if not found:
                undecided=True
        if signs and min(signs)<0:
            continue
        (unresolved if undecided else viable).append(cell)
    if len(viable)==1 and not unresolved:
        return viable[0]
    candidates = list(dict.fromkeys(viable+unresolved))
    if not candidates:
        raise BoundaryAmbiguity(f"No controlled native forward cell t={clock}")
    if qm!=0:
        length = min(1/np.max(np.linalg.norm(field.gradient[c],axis=1)) for c in candidates)
        uv = np.array([(i/3,j/3) for total in range(4) for i in range(total+1) for j in [total-i]])
        xy = state[:2]+length*(uv-.3)
        laws = [np.array([field.local_quadratures(*field.local_coordinates(c,*p)) for p in xy]) for c in candidates]
        for law in laws[1:]:
            scale = max(np.linalg.norm(law),np.linalg.norm(laws[0]),np.finfo(float).tiny)
            if np.linalg.norm(law-laws[0])>4096*EPS*scale:
                raise BoundaryAmbiguity(f"Controlled native grazing unresolved t={clock}, cells={candidates}")
    return hint if hint in candidates else candidates[0]


def native_local_rhs(field,cell,qm,drive):
    origin,a,cx,cy = field.origin[cell],field.inverse[cell],field.gx[cell],field.gy[cell]
    def rhs(clock,state):
        dx,dy = state[0]-origin[0],state[1]-origin[1]
        u,v = a[0,0]*dx+a[0,1]*dy,a[1,0]*dx+a[1,1]*dy
        gx,gy = field.cubic(cx,u,v),field.cubic(cy,u,v)
        angle,voltage,_ = drive.sample(clock)
        co,si = math.cos(angle),math.sin(angle)
        return np.array([state[2],state[3],-qm*voltage*(gx.imag*co+gx.real*si),
                         -qm*voltage*(gy.imag*co+gy.real*si)])
    return rhs


def integrate_native_control(field,initial,charge,mass,drive,start_time,end_time,*,
                             steps_per_fast_cycle=64,sample_frequency_hz=100000.,samples_per_reference_cycle=32,
                             rtol=2e-11,atol=(2e-15,2e-15,2e-11,2e-11),tolerance=256*EPS,radius=.008,progress=None):
    """SI native-P4 trajectory, with exact element crossings and no nudges.

    ``field`` contains unit-voltage quadratures. Leaving the declared disk or
    unresolved ownership raises; it is never converted to a retained outcome.
    Selected validation trajectories must remain safely inside the aperture.
    """
    initial = np.asarray(initial,float)
    if (initial.shape!=(4,) or not np.all(np.isfinite(initial)) or mass<=0 or end_time<=start_time
            or sample_frequency_hz<=0 or steps_per_fast_cycle<16 or samples_per_reference_cycle<16):
        raise ValueError("invalid controlled native problem")
    count = max(1,int(math.ceil((end_time-start_time)*sample_frequency_hz*samples_per_reference_cycle)))
    grid = np.linspace(start_time,end_time,count+1)
    states,owners = np.empty((count+1,4)),np.empty(count+1,np.int32)
    qm = charge/mass
    maximum_gradient = float(np.max(np.linalg.norm(field.gradient,axis=-1)))
    cell = int(field._finder(initial[0],initial[1]))
    if cell<0 or np.linalg.norm(initial[:2])>=radius:
        raise GeometryAuditError("controlled native initial point outside validation disk")
    initial_tol = clock_membership_tolerance(start_time,np.linalg.norm(initial[2:]),maximum_gradient,tolerance)
    cell = forward_cell_controlled(field,cell,initial,start_time,qm,drive,initial_tol)
    states[0],owners[0] = initial,cell
    max_step = 1/(drive.max_fast_frequency_hz*steps_per_fast_cycle)
    if drive.end_frequency_hz!=drive.frequency_hz or drive.final_amplitude_ratio!=1:
        max_step=min(max_step,drive.ramp_duration_s/16)
    def create(clock,state,owner):
        return DOP853(native_local_rhs(field,owner,qm,drive),clock,state,end_time,
                      max_step=max_step,rtol=rtol,atol=atol)
    solver = create(start_time,initial,cell)
    cursor,steps,nfev,zero_time = 1,0,0,0
    lower,sample_lower = math.inf,math.inf
    crossings=[]
    started=last_progress=time.perf_counter()
    maximum_tolerance=initial_tol
    maximum_conversion_residual=0.
    while solver.status=="running":
        previous=solver.t
        solver.step()
        if solver.status=="failed":
            raise GeometryAuditError("controlled native solver failed")
        dense=solver.dense_output()
        bary=dense_barycentric(dense,field.origin[cell],field.gradient[cell])
        speed=max(float(np.linalg.norm(solver.y[2:])),float(np.linalg.norm(dense(previous)[2:])))
        tol=clock_membership_tolerance(solver.t,speed,maximum_gradient,tolerance)
        maximum_tolerance=max(maximum_tolerance,tol)
        steps+=1
        if steps==1:
            for fraction in (.173,.617,1.):
                actual=field.gradient[cell]@(dense(previous+fraction*(solver.t-previous))[:2]-field.origin[cell]);actual[0]+=1
                residual=float(np.max(abs(bernstein_value(bary,fraction)-actual)))
                maximum_conversion_residual=max(maximum_conversion_residual,residual)
                # Forming t0 + u*h and subtracting t0 in SciPy's evaluator
                # rounds global time. Compare within the SAME clock envelope
                # used by the whole-step geometry audit, never a fitted bound.
                if residual>tol:
                    raise GeometryAuditError("controlled native dense geometry conversion mismatch")
        event=first_exit(bary,tol)
        fraction=1. if event is None else event[0]
        retained,_=split_bernstein(bary,fraction)
        lower=min(lower,membership_bound(retained,tol))
        stop=solver.t if event is None else previous+(solver.t-previous)*fraction
        end=int(np.searchsorted(grid,stop,side="right"))
        if end>cursor:
            output=dense(grid[cursor:end]).T
            weights=(output[:,:2]-field.origin[cell])@field.gradient[cell].T;weights[:,0]+=1
            sample_lower=min(sample_lower,float(weights.min()))
            if weights.min() < -tol or np.any(np.linalg.norm(output[:,:2],axis=1)>radius):
                raise GeometryAuditError("controlled native output outside its audited cell/disk")
            states[cursor:end],owners[cursor:end]=output,cell
            cursor=end
        if event is not None and stop<end_time:
            state=dense(stop)
            other=forward_cell_controlled(field,cell,state,stop,qm,drive,tol)
            if other==cell:
                raise GeometryAuditError("controlled native ownership did not change")
            crossings.append({"time_s":float(stop),"from":cell,"to":other,
                              "hidden_from_endpoint_test":event[2],"barycentric_tolerance":tol})
            zero_time=zero_time+1 if stop==previous else 0
            if zero_time>8 or len(crossings)>200000:
                raise GeometryAuditError("controlled native boundary chatter")
            nfev+=solver.nfev
            cell=other;solver=create(stop,state,cell)
            if not np.array_equal(solver.y,state):
                raise GeometryAuditError("controlled native crossing changed state")
        now=time.perf_counter()
        if progress is not None and now-last_progress>30:
            progress({"time_s":float(stop),"steps":steps,"crossings":len(crossings)})
            last_progress=now
    nfev+=solver.nfev
    if cursor!=len(grid) or not np.all(np.isfinite(states)):
        raise GeometryAuditError("controlled native output incomplete")
    diagnostics={"method":"DOP853","checked_steps":steps,"crossings":len(crossings),
                 "minimum_barycentric_bound":lower,"minimum_sample_barycentric":sample_lower,
                 "maximum_clock_aware_barycentric_tolerance":maximum_tolerance,
                 "maximum_conversion_residual":maximum_conversion_residual,
                 "position_nudges":0,"velocity_nudges":0,
                 "force":"native P4 polynomial gradient, variable amplitude and integral phase; no harmonic force"}
    return AuditedRFRun(RFRun(grid,states,"completed",nfev,time.perf_counter()-started,None),owners,crossings,diagnostics)
