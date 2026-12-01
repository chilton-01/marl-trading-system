"""Performance metrics with uncertainty. Returns are per-period simple returns."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

PERIODS = 252


def _clean(r) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return r[np.isfinite(r)]


def sharpe(r, rf_daily: float = 0.0, periods: int = PERIODS) -> float:
    r = _clean(r) - rf_daily
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(np.sqrt(periods) * r.mean() / sd) if sd > 0 else 0.0


def sortino(r, rf_daily: float = 0.0, periods: int = PERIODS) -> float:
    r = _clean(r) - rf_daily
    dd = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(np.sqrt(periods) * r.mean() / dd) if dd > 0 else 0.0


def max_drawdown(r) -> float:
    nav = np.cumprod(1 + _clean(r))
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    return float(np.max(1 - nav / peak)) if len(nav) else 0.0


def cagr(r, periods: int = PERIODS) -> float:
    r = _clean(r)
    if len(r) == 0:
        return 0.0
    growth = np.prod(1 + r)
    return float(growth ** (periods / len(r)) - 1)


def annual_vol(r, periods: int = PERIODS) -> float:
    r = _clean(r)
    return float(r.std(ddof=1) * np.sqrt(periods)) if len(r) > 1 else 0.0


def probabilistic_sharpe(r, benchmark_sr_annual: float = 0.0, periods: int = PERIODS) -> float:
    """P(true Sharpe > benchmark) given skew/kurtosis and sample length (Bailey & Lopez de Prado)."""
    r = _clean(r)
    n = len(r)
    if n < 10 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    sr_b = benchmark_sr_annual / np.sqrt(periods)
    skew, kurt = stats.skew(r), stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - sr_b) * np.sqrt(n - 1) / denom))


def deflated_sharpe(r, n_trials: int, sr_trials_var: float, periods: int = PERIODS) -> float:
    """PSR against the expected maximum Sharpe of `n_trials` unskilled configurations.

    `sr_trials_var` is the variance of per-period Sharpe ratios across the trials tried.
    """
    if n_trials < 2:
        return probabilistic_sharpe(r)
    g = 0.5772156649
    sr0 = np.sqrt(sr_trials_var) * (
        (1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e))
    )
    return probabilistic_sharpe(r, benchmark_sr_annual=sr0 * np.sqrt(periods), periods=periods)


def stationary_bootstrap_ci(
    r,
    stat_fn: Callable[[np.ndarray], float] = sharpe,
    n_boot: int = 500,
    mean_block: float = 10.0,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Politis-Romano stationary bootstrap percentile CI (preserves serial dependence)."""
    r = _clean(r)
    n = len(r)
    if n < 20:
        return float("nan"), float("nan")
    idx = _stationary_indices(n, n_boot, mean_block, seed)
    vals = np.array([stat_fn(r[i]) for i in idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def _stationary_indices(n: int, n_boot: int, mean_block: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_boot)
    restart = rng.random((n_boot, n)) < 1.0 / mean_block
    starts = rng.integers(0, n, (n_boot, n))
    for j in range(1, n):
        idx[:, j] = np.where(restart[:, j], starts[:, j], (idx[:, j - 1] + 1) % n)
    return idx


def sharpe_diff_ci(
    r, b, n_boot: int = 500, mean_block: float = 10.0, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Paired stationary-bootstrap CI of Sharpe(r) - Sharpe(b): the risk-adjusted edge over a benchmark."""
    r, b = np.asarray(r, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(r) & np.isfinite(b)
    r, b = r[ok], b[ok]
    n = len(r)
    if n < 20:
        return float("nan"), float("nan")
    vals = np.array([sharpe(r[i]) - sharpe(b[i]) for i in _stationary_indices(n, n_boot, mean_block, seed)])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def summarize(r, rf_daily: float = 0.0, turnover=None, exposure=None, seed: int = 0) -> dict:
    r = _clean(r)
    lo, hi = stationary_bootstrap_ci(r, lambda x: sharpe(x, rf_daily), seed=seed)
    out = {
        "n_days": len(r),
        "cagr": cagr(r),
        "ann_vol": annual_vol(r),
        "sharpe": sharpe(r, rf_daily),
        "sharpe_ci_lo": lo,
        "sharpe_ci_hi": hi,
        "psr_vs_0": probabilistic_sharpe(r - rf_daily),
        "sortino": sortino(r, rf_daily),
        "max_drawdown": max_drawdown(r),
    }
    out["calmar"] = out["cagr"] / out["max_drawdown"] if out["max_drawdown"] > 0 else 0.0
    if turnover is not None:
        out["avg_daily_turnover"] = float(np.mean(turnover))
    if exposure is not None:
        out["avg_exposure"] = float(np.mean(exposure))
    return out
