"""Phase-aware secular diagnostics for RF chirps; all times are physical.

Local trend extraction is a filter, not an exact averaging transformation.
Peak diagnostics apply to nearly radial oscillations with slowly turning axes.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.signal import find_peaks
from scipy.special import beta


def leading_radial_period(model, radius_rho: float, order: int, reference_frequency_hz: float):
    """Period in seconds of the leading isotropic pseudopotential orbit."""
    if radius_rho <= 0 or order < 2 or reference_frequency_hz <= 0:
        raise ValueError("positive radius/frequency and order >= 2 required")
    coefficient = model.coupling**2/4*order**2*(abs(model.cosine[order])**2+abs(model.sine[order])**2)
    if coefficient <= 0:
        raise ValueError("leading mode has zero intensity")
    power = 2*order-2
    tau_period = 4*radius_rho**(1-power/2)/np.sqrt(2*coefficient)*beta(1/power,.5)/power
    return float(tau_period/(2*np.pi*reference_frequency_hz))


def phase_aware_trend(time_s, positions_m, phase_rad, *, centre_stride: int = 32,
                      half_window_cycles: float = 1.) -> dict:
    """Fit quadratic trend + actual RF quadratures and linear RF drift.

    Window boundaries follow phase. Regression uses actual times on the
    uniform-time input, not equal-phase weights. No endpoint extrapolation.
    Returns slow position/velocity and fitted RF RMS displacement at centres.
    """
    t,y,phase = np.asarray(time_s,float),np.asarray(positions_m,float),np.asarray(phase_rad,float)
    if (t.ndim != 1 or y.shape != (len(t),2) or phase.shape != t.shape or len(t)<32
            or not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(phase))
            or np.any(np.diff(t)<=0) or np.any(np.diff(phase)<=0)):
        raise ValueError("finite, ordered time/phase and two-dimensional coordinates required")
    if not isinstance(centre_stride,int) or centre_stride < 1 or half_window_cycles <= 0:
        raise ValueError("positive stride and half-window required")
    # Dense segment grids are uniform except for a possible last event sample.
    # Unequal sample spacing is handled by trapezoidal time weights below.
    delta = 2*np.pi*half_window_cycles
    result = {k:[] for k in ("time_s","position_m","velocity_m_s","micromotion_rms_m","condition")}
    for index in range(0,len(t),centre_stride):
        if phase[index]-delta < phase[0] or phase[index]+delta > phase[-1]:
            continue
        lo = np.searchsorted(phase,phase[index]-delta,side="left")
        hi = np.searchsorted(phase,phase[index]+delta,side="right")
        if hi-lo < 16:
            raise ValueError("RF window undersampled")
        times = t[lo:hi]
        scale = (times[-1]-times[0])/(2*half_window_cycles)
        u = (times-t[index])/scale
        angle = phase[lo:hi]-phase[index]
        co,si = np.cos(angle),np.sin(angle)
        design = np.column_stack((np.ones_like(u),u,u*u,co,si,u*co,u*si))
        weights = np.empty(len(times))
        weights[0],weights[-1] = (times[1]-times[0])/2,(times[-1]-times[-2])/2
        weights[1:-1] = (times[2:]-times[:-2])/2
        root = np.sqrt(weights/weights.mean())
        weighted = design*root[:,None]
        fit,_,rank,singular = np.linalg.lstsq(weighted,y[lo:hi]*root[:,None],rcond=None)
        if rank != 7 or singular[0]/singular[-1] > 1e8:
            raise ValueError("ill-conditioned RF filter window")
        result["time_s"].append(t[index])
        result["position_m"].append(fit[0])
        result["velocity_m_s"].append(fit[1]/scale)
        result["micromotion_rms_m"].append(np.sqrt((np.sum(fit[3]**2)+np.sum(fit[4]**2))/2))
        result["condition"].append(singular[0]/singular[-1])
    if len(result["time_s"]) < 8:
        raise ValueError("not enough complete RF windows")
    return {k:np.asarray(v) for k,v in result.items()}


def radial_turning_diagnostics(trend: dict, expected_period_s: float, *, start_s: float | None = None,
                               end_s: float | None = None) -> dict:
    """Locate radial maxima, reporting twice their spacing as a full period.

    Axial-line angles are modulo pi; their slope measures precession. This
    convention is restricted to nearly radial orbits and checked by peak
    spacing scatter. At least three radial maxima are required.
    """
    t,y = trend["time_s"],trend["position_m"]
    if expected_period_s <= 0:
        raise ValueError("positive expected period required")
    distance = max(2,int(.3*expected_period_s/np.median(np.diff(t))))
    r2 = np.sum(y*y,axis=1)
    indices,_ = find_peaks(r2,distance=distance,prominence=.05*np.ptp(r2))
    spline = CubicSpline(t,r2)
    coordinate = CubicSpline(t,y,axis=0)
    peak_times = []
    for index in indices:
        lo,hi = t[index-1],t[index+1]
        if spline(lo,1) <= 0 or spline(hi,1) >= 0:
            continue
        peak = brentq(lambda v:float(spline(v,1)),lo,hi,xtol=1e-14)
        if (start_s is None or peak >= start_s) and (end_s is None or peak <= end_s):
            peak_times.append(peak)
    if len(peak_times)<3:
        raise ValueError(f"need >=3 radial maxima, found {len(peak_times)}")
    peak_times = np.asarray(peak_times)
    positions = coordinate(peak_times)
    radii = np.linalg.norm(positions,axis=1)
    periods = 2*np.diff(peak_times)
    angles = np.unwrap(2*np.arctan2(positions[:,1],positions[:,0]))/2
    centred = peak_times-peak_times.mean()
    slope,intercept = np.polyfit(centred,angles,1)
    residual = angles-(slope*centred+intercept)
    return {"full_period_s":float(np.mean(periods)),
            "period_relative_std":float(np.std(periods)/np.mean(periods)),
            "mean_turning_radius_m":float(np.mean(radii)),
            "turning_radius_std_m":float(np.std(radii)),
            "precession_rad_s":float(slope),"line_angle_residual_rms_rad":float(np.sqrt(np.mean(residual**2))),
            "micromotion_rms_at_turning_m":float(np.mean(np.interp(peak_times,t,trend["micromotion_rms_m"]))),
            "radial_maxima_count":len(peak_times),"peak_times_s":peak_times.tolist()}
