import numpy as np

from marlfin.evaluation.sequential import (
    mean_confidence_sequence,
    promotion_signal,
    risk_matched_excess,
)


def _heavy(rng, shape, mean=0.0, sd=0.01):
    return mean + sd * rng.standard_t(5, shape) / np.sqrt(5 / 3)


def test_false_promotion_rate_under_the_null_stays_near_alpha():
    rng = np.random.default_rng(0)
    x = _heavy(rng, (1500, 1500))  # 1500 paths of 1500 zero-mean heavy-tailed days
    ever = 0
    for path in x:
        lo, _ = mean_confidence_sequence(path, alpha=0.05)
        ever += bool(np.nanmax(lo) > 0)
    assert ever / len(x) <= 0.07  # checked every day, stopped at any time


def test_a_real_edge_is_eventually_detected():
    rng = np.random.default_rng(1)
    lo, hi = mean_confidence_sequence(_heavy(rng, 4000, mean=0.0006))
    assert np.nanmax(lo) > 0 and hi[-1] > lo[-1]


def test_bounds_use_only_the_past():
    rng = np.random.default_rng(2)
    x = _heavy(rng, 800)
    lo, hi = mean_confidence_sequence(x)
    y = x.copy()
    y[500:] += 5.0
    lo2, hi2 = mean_confidence_sequence(y)
    np.testing.assert_allclose(lo[:500], lo2[:500])
    np.testing.assert_allclose(hi[:500], hi2[:500])


def test_risk_matched_excess_is_zero_for_the_benchmark_itself():
    rng = np.random.default_rng(3)
    b = _heavy(rng, 600, 0.0003)
    assert np.allclose(risk_matched_excess(b, b), 0.0)


def test_half_cash_benchmark_mix_is_not_an_edge():
    rng = np.random.default_rng(4)
    b = _heavy(rng, 3000, 0.0004)
    assert abs(risk_matched_excess(0.5 * b, b)[300:].mean()) < 1e-4  # de-risking alone earns nothing


def test_promotion_requires_both_long_record_and_recent_edge():
    rng = np.random.default_rng(5)
    b = _heavy(rng, 3000, 0.0003)
    good = b + _heavy(rng, 3000, 0.001, 0.003)
    assert promotion_signal(good, b)[-1]
    decayed = np.concatenate([good[:2500], b[2500:] - 0.002])  # edge flips negative for the last 500 days
    assert not promotion_signal(decayed, b)[-1]
    assert not promotion_signal(b + _heavy(rng, 3000, 0.0, 0.003), b)[-1]
