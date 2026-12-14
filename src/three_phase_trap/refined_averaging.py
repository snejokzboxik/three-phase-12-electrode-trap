"""Opt-in V18/V19 refinement in acceleration-spectrum conventions.

Thresholds are calibrated parameters, not sufficient RF stability conditions.
The original external_spectral V10 API and all frozen V5 outcomes are unchanged.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from .external_spectral import coefficients, values, radial


def gradient_variation_bound(terms, z):
    """D with chi(z+delta) <= chi(z)+D for |delta| <= mu(z)."""
    terms = list(terms)
    f, h = coefficients(terms)
    z = np.asarray(z, complex)
    fv, hv, _, _ = values(terms, z)
    mu, r = abs(fv) + abs(hv), abs(z)
    d2f = np.polynomial.polynomial.polyval(z, np.polynomial.polynomial.polyder(f[1:], 2))
    d2h = np.polynomial.polynomial.polyval(z, np.polynomial.polynomial.polyder(h[1:], 2))
    result = mu * (abs(d2f) + abs(d2h))
    for k, fr, fi, hr, hi in terms:
        k = int(k)
        amplitude = (k - 1) * (abs(complex(fr, fi)) + abs(complex(hr, hi)))
        for j in range(2, k - 1):
            result += amplitude * math.comb(k - 2, j) * r ** (k - 2 - j) * mu ** j
    return result


def slow_primitives(terms, z, v, phase=0.):
    """Periodic primitives P,S at fixed centre z and physical tau-velocity v."""
    f, h, df, dh = values(terms, z)
    v = np.asarray(v, complex)
    a = np.conj(df) * h * np.exp(2j * phase)
    b = np.conj(dh) * f * np.exp(-2j * phase)
    dv = np.conj((df * np.exp(-1j * phase) + dh * np.exp(1j * phase)) * v)
    dtv = np.conj((-1j * df * np.exp(-1j * phase) + 1j * dh * np.exp(1j * phase)) * v)
    return -(a - b) / (2j) - 2 * dv, (a + b) / 4 + 2 * dtv


def corrected_centre_state(terms, state, phase=0.):
    state = np.asarray(state, float)
    if state.shape[-1] != 4 or not np.isfinite(state).all() or not math.isfinite(phase):
        raise ValueError('Finite centre states [...,4] and phase required')
    z, v = state[..., 0] + 1j * state[..., 1], state[..., 2] + 1j * state[..., 3]
    p, s = slow_primitives(terms, z, v, phase)
    return np.stack([(z - s).real, (z - s).imag, (v - p).real, (v - p).imag], axis=-1)


def domain_margins(terms, z, theta=.27, lam=.5):
    if not math.isfinite(theta) or theta <= 0 or not math.isfinite(lam) or lam < 0:
        raise ValueError('theta>0 and lambda>=0 required')
    f, h, df, dh = values(terms, z)
    return 1 - abs(np.asarray(z)) - abs(f) - abs(h), theta - abs(df) - abs(dh) - lam * gradient_variation_bound(terms, z)


def refined_radial_predictions(terms, g, eta, starts, phase=0., theta=.27, lam=.5, correct=True):
    """Central branch, using energy and angular momentum at the corrected start.

    This is boundary inaccessibility in an autonomous slow model, not an explicit
    finite-time escape computation. Starts have unit disk velocity as in V10.
    """
    terms = list(terms)
    if not radial(terms):
        raise ValueError('Central spectrum required; use refined_slow_prediction otherwise')
    if not math.isfinite(g) or g <= 0 or not math.isfinite(eta) or eta < 0:
        raise ValueError('g>0 and eta>=0 required')
    starts = np.asarray(starts, float)
    if starts.ndim != 2 or starts.shape[1] != 4 or not np.isfinite(starts).all():
        raise ValueError('Finite starts [n,4] required')
    domain_margins(terms, 0., theta, lam)
    state = starts.copy()
    state[:, 2:] *= g * math.sqrt(eta)
    if correct:
        state = corrected_centre_state(terms, state, phase)
    z, v = state[:, 0] + 1j * state[:, 1], state[:, 2] + 1j * state[:, 3]
    f, h, _, _ = values(terms, z)
    energy = abs(v) ** 2 + abs(f) ** 2 + abs(h) ** 2
    momentum2 = np.imag(np.conj(z) * v) ** 2
    # Both radial constraints are monotone, so evaluate energy at their radius.
    amu = brentq(lambda r: float(domain_margins(terms, r, theta, lam)[0]), 0., 1., xtol=5e-15)
    margin = lambda r: float(domain_margins(terms, r, theta, lam)[1])
    if margin(0.) < 0:
        return np.zeros(len(starts), bool)
    achi = 1. if margin(1.) >= 0 else brentq(margin, 0., 1., xtol=5e-15)
    radius = min(amu, achi)
    if radius == 0:
        return np.zeros(len(starts), bool)
    ff, hh, _, _ = values(terms, radius)
    barrier = abs(ff) ** 2 + abs(hh) ** 2 + momentum2 / radius ** 2
    return (abs(z) < radius) & (energy < barrier)


def refined_slow_prediction(terms, centre_state, periods, phase=0., theta=.27, lam=.5,
                            rtol=2e-9, atol=2e-11, max_step_rf=1/32):
    """Noncentral leading slow dynamics, corrected start and domain exit events.

    Direct polynomial D, adaptive DOP853 and event detection differ from the
    archived grid/Verlet implementation. Intended for diagnostics, not a promise
    to reproduce every long sensitive binary fate of that discretization.
    A negative prediction means 'unprotected by model', not proven RF loss.
    """
    if not math.isfinite(periods) or periods < 0 or not math.isfinite(max_step_rf) or max_step_rf <= 0:
        raise ValueError('Finite nonnegative horizon and positive step required')
    terms = list(terms)
    state = corrected_centre_state(terms, centre_state, phase)
    if state.shape != (4,):
        raise ValueError('One centre state [4] required')
    def margins(y):
        return domain_margins(terms, complex(*y[:2]), theta, lam)
    a, b = margins(state)
    if a <= 0 or b < 0:
        return dict(protected=False, reached_RF=0., status='outside_effective_domain')
    if periods == 0:
        return dict(protected=True, reached_RF=0., status='protected_by_model')
    def rhs(t, y):
        f, h, df, dh = values(terms, complex(*y[:2]))
        acc = -np.conj(df) * f - np.conj(dh) * h
        return [y[2], y[3], acc.real, acc.imag]
    def geometry(t, y):
        return margins(y)[0]
    def gradient(t, y):
        return margins(y)[1]
    geometry.terminal = gradient.terminal = True
    geometry.direction = gradient.direction = -1
    sol = solve_ivp(rhs, (0., 2 * np.pi * periods), state, method='DOP853', rtol=rtol, atol=atol,
                    max_step=2 * np.pi * max_step_rf, events=[geometry, gradient])
    return dict(protected=bool(sol.success and sol.status == 0), reached_RF=float(sol.t[-1] / (2 * np.pi)),
                status='numerical_error' if not sol.success else 'unprotected_by_model' if sol.status else 'protected_by_model')
