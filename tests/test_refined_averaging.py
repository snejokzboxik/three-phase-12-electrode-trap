"""Independent mathematical checks of the optional micromotion refinement."""
import numpy as np
import pytest
from three_phase_trap.external_spectral import envelopes, values, radial_predictions
from three_phase_trap.refined_averaging import (
    gradient_variation_bound, slow_primitives, corrected_centre_state,
    refined_radial_predictions, refined_slow_prediction, domain_margins,
)


def test_gradient_bound_survives_interference_and_origin():
    terms = [[2, .02, -.01, .01, .01], [4, -.04, .03, -.01, .02], [7, .02, .01, -.03, 0.]]
    z = np.array([0., .3 + .2j, -.4 + .1j, .7j])
    mu, chi = envelopes(terms, z)
    d = gradient_variation_bound(terms, z)
    for radius in np.linspace(0, 1, 7):
        delta = radius * mu[:, None] * np.exp(2j * np.pi * np.arange(93) / 93)
        _, actual = envelopes(terms, z[:, None] + delta)
        assert np.all(actual <= (chi + d)[:, None] + 1e-14)


@pytest.mark.parametrize('p,n', [(2, 7), (4, 8), (6, 12)])
def test_radial_bound_equals_exact_outward_gradient_change(p, n):
    terms = [[p, .017, .011, 0., 0.], [n, 0., 0., -.029, .003]]
    z = np.linspace(0., .95, 31) * np.exp(.37j)
    mu, chi = envelopes(terms, z)
    _, outer = envelopes(terms, abs(z) + mu)
    np.testing.assert_allclose(gradient_variation_bound(terms, z), outer - chi, atol=1e-15, rtol=2e-13)


def test_primitives_have_required_phase_derivatives():
    terms = [[2, .02, .01, -.003, .005], [5, -.03, .02, .01, .04]]
    z, v, t = .41 - .22j, .014 + .021j, 1.7
    step = 1e-5
    p, s = slow_primitives(terms, z, v, t)
    pp, sp = slow_primitives(terms, z, v, t + step)
    pm, sm = slow_primitives(terms, z, v, t - step)
    f, h, df, dh = values(terms, z)
    q = -np.conj(df) * h * np.exp(2j * t) - np.conj(dh) * f * np.exp(-2j * t)
    q -= 2 * np.conj((-1j * df * np.exp(-1j * t) + 1j * dh * np.exp(1j * t)) * v)
    np.testing.assert_allclose((pp - pm) / (2 * step), q, atol=2e-13)
    np.testing.assert_allclose((sp - sm) / (2 * step), p, atol=2e-13)


def test_disable_refinement_recovers_original_radial_criterion():
    terms = [[4, 0., .02, 0., 0.], [8, 0., 0., 0., -.014]]
    starts = np.random.default_rng(39).uniform(-.65, .65, (1000, 4))
    expected = radial_predictions(terms, .02, 1.3, starts)[2]
    actual = refined_radial_predictions(terms, .02, 1.3, starts, theta=.244, lam=0, correct=False)
    np.testing.assert_array_equal(actual, expected)


def test_phase_periodicity_and_frozen_physical_start():
    terms = [[2, 0., .04, 0., 0.], [7, 0., 0., 0., -.047]]
    state = np.array([.5, .2, .01, -.02])
    old = state.copy()
    a = corrected_centre_state(terms, state, .7)
    b = corrected_centre_state(terms, state, .7 + 2 * np.pi)
    np.testing.assert_allclose(a, b, atol=1e-16)
    np.testing.assert_array_equal(state, old)


def test_zero_field_and_central_exclusion_are_model_labels():
    assert gradient_variation_bound([[2, .1, 0., 0., 0.]], .3j) == 0
    result = refined_slow_prediction([[2, .4, 0., 0., 0.]], [0., 0., 0., 0.], 2)
    assert result['status'] == 'outside_effective_domain'
    result = refined_slow_prediction([[2, 0., 0., 0., 0.]], [.1, 0., 1., 0.], 1)
    assert not result['protected']
    assert abs(result['reached_RF'] - .9 / (2 * np.pi)) < 1e-10


def test_slow_branch_matches_harmonic_solution_at_short_safe_horizon():
    terms = [[2, .05, 0., 0., 0.]]
    result = refined_slow_prediction(terms, [.1, .2, .001, -.003], 3)
    assert result['protected'] and result['reached_RF'] == 3


def test_reject_invalid_domain_or_central_assumptions():
    with pytest.raises(ValueError):
        domain_margins([[2, .1, 0., 0., 0.]], 0., lam=-1)
    with pytest.raises(ValueError):
        refined_radial_predictions([[2, .1, 0., 0., 0.], [4, .03, 0., 0., 0.]], .1, 1., [[0., 0., 0., 0.]])
    with pytest.raises(ValueError):
        refined_slow_prediction([[2, .1, 0., 0., 0.]], [0., 0., 0., 0.], -1)
