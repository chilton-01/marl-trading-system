"""Anytime-valid evidence for a live strategy: a confidence sequence for the mean of a daily series.

Unlike a fixed-sample test, the bound stays valid when it is checked every day and stopped on at any time
(Robbins' normal-mixture boundary, Howard et al. 2021). The scale is a causal running std, so the guarantee
is approximate for heavy-tailed returns; `tests/test_sequential.py` measures the false-promotion rate.
"""

from __future__ import annotations

import numpy as np

MIN_OBS = 60


def mean_confidence_sequence(
    x, alpha: float = 0.05, tuning_days: int = 250, min_obs: int = MIN_OBS
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided (1 - alpha) confidence sequence for the mean of x, one bound per day (NaN until `min_obs`)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    t = np.arange(1, n + 1)
    mean = np.cumsum(x) / t
    sq = np.cumsum(x**2)
    sd = np.sqrt(np.maximum(sq / t - mean**2, 0.0) * t / np.maximum(t - 1, 1))  # running std, uses data to t only
    m = float(tuning_days)
    radius = sd * np.sqrt((t + m) * (np.log((t + m) / m) + 2.0 * np.log(2.0 / alpha))) / t
    lo, hi = mean - radius, mean + radius
    lo[: min_obs - 1] = hi[: min_obs - 1] = np.nan
    return lo, hi


def risk_matched_excess(strategy, benchmark, min_obs: int = MIN_OBS) -> np.ndarray:
    """Strategy return minus the benchmark diluted with cash to the strategy's running volatility.

    Positive mean means the strategy beat holding the benchmark at the same risk, with no leverage.
    The dilution ratio on day t uses data to t-1 only.
    """
    s, b = np.asarray(strategy, float), np.asarray(benchmark, float)
    n = len(s)
    t = np.arange(1, n + 1)

    def run_sd(x):
        mean = np.cumsum(x) / t
        return np.sqrt(np.maximum(np.cumsum(x**2) / t - mean**2, 0.0))

    ratio = np.ones(n)
    ss, sb = run_sd(s), run_sd(b)
    ok = (t[:-1] >= min_obs) & (sb[:-1] > 0)
    ratio[1:] = np.where(ok, np.clip(ss[:-1] / np.where(sb[:-1] > 0, sb[:-1], 1.0), 0.0, 1.0), 1.0)
    return s - ratio * b


def promotion_signal(strategy, benchmark, alpha: float = 0.05, recent_days: int = 252) -> np.ndarray:
    """True on day t when the evidence available at the close of t supports trading the strategy.

    Needs the full-history lower bound above zero and a positive risk-matched edge over the last `recent_days`
    (so a strategy whose edge has decayed is dropped even though its old record is still good).
    """
    a = risk_matched_excess(strategy, benchmark)
    lo, _ = mean_confidence_sequence(a, alpha)
    recent = np.full(len(a), np.nan)
    c = np.cumsum(np.insert(a, 0, 0.0))
    idx = np.arange(recent_days, len(a) + 1)
    recent[recent_days - 1 :] = (c[idx] - c[idx - recent_days]) / recent_days
    return (np.nan_to_num(lo, nan=-1.0) > 0.0) & (np.nan_to_num(recent, nan=-1.0) > 0.0)
