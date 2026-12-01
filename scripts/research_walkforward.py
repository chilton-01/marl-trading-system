"""Prespecified candidate study. Parameters come from the literature, not from this data; only a handful are tried.

Every candidate runs through the production engine (same costs, same next-close fills). Results are
reported for the full history and for two non-overlapping halves so a candidate that only works in one is visible.
"""

from __future__ import annotations

import numpy as np

from marlfin.evaluation.metrics import sharpe, sharpe_diff_ci, summarize
from marlfin.trading.compare import run_backtest
from marlfin.trading.feed import load_panel
from marlfin.trading.strategies import (
    STRATEGIES,
    TREND_WINDOW,
    MarketContext,
    _inv_vol,
    hrp,
    inverse_vol,
)

NOFLAGS = "risk.drawdown_breaker=false,risk.turnover_cap=false"


def monthly(fn):
    """Decide only on the first trading day of a month; otherwise hold what the book holds."""

    def wrapped(ctx, t, acct):
        d = ctx.dates
        if t > 0 and d[t].month == d[t - 1].month and acct.w.sum() > 0:
            return acct.w
        return fn(ctx, t, acct)

    return wrapped


def _above_sma(ctx, t, window=TREND_WINDOW):
    if t < window:
        return np.ones(ctx.n_assets, dtype=bool)
    return ctx.close[t] > ctx.close[t - window + 1 : t + 1].mean(axis=0)


def trend_ew(ctx, t, acct):
    return np.full(ctx.n_assets, 1.0 / ctx.n_assets) * _above_sma(ctx, t)


def trend_invvol(ctx, t, acct):
    return _inv_vol(ctx, t) * _above_sma(ctx, t)


def _mom(ctx, t, lookback=252, skip=21):
    if t < lookback + skip:
        return np.ones(ctx.n_assets)
    return ctx.close[t - skip] / ctx.close[t - lookback] - 1.0


def mom_filter_invvol(ctx, t, acct):
    """Positive 12-1 month momentum and above the 200-day average, inverse-vol weighted."""
    return _inv_vol(ctx, t) * (_above_sma(ctx, t) & (_mom(ctx, t) > 0))


def top_half_trend(ctx, t, acct):
    """Hold the 3 strongest 12-1 momentum assets that are also above their 200-day average, inverse-vol weighted."""
    m = _mom(ctx, t)
    keep = np.zeros(ctx.n_assets, dtype=bool)
    keep[np.argsort(-m)[:3]] = True
    return _inv_vol(ctx, t) * (keep & _above_sma(ctx, t))


CANDIDATES = {
    "benchmark_ew_hold": None,
    "equal_weight(daily)": STRATEGIES["equal_weight"],
    "inverse_vol(daily)": inverse_vol,
    "hrp(daily)": hrp,
    "inverse_vol(monthly)": monthly(inverse_vol),
    "hrp(monthly)": monthly(hrp),
    "trend_ew(monthly)": monthly(trend_ew),
    "trend_invvol(monthly)": monthly(trend_invvol),
    "mom_trend_invvol(monthly)": monthly(mom_filter_invvol),
    "top3_trend(monthly)": monthly(top_half_trend),
}


def with_cash_yield(eng, annual: float) -> np.ndarray:
    """Add interest on the previous day's cash balance. The simulator itself pays none."""
    eq = np.array([c["equity"] for c in eng.curve])
    cash = np.array([c["cash"] for c in eng.curve])
    return eng.returns() + (cash[:-1] / eq[:-1]) * annual / 252


def main():
    panel, _ = load_panel("data/real")
    ctx = MarketContext(panel)
    strategies = {k: v for k, v in CANDIDATES.items() if v is not None}
    runs = {k: run_backtest(ctx, "equal_weight", 10_000, {"equal_weight": fn}, NOFLAGS)
            for k, fn in strategies.items()}  # flag choices are fixed, so each runs under that slot
    first = next(iter(runs.values()))
    dates = np.array([c["date"] for c in first.curve[1:]])
    bench = first.bench_returns()
    split = "2016-01-01"
    windows = {"FULL": np.ones(len(dates), bool), "H1<2016": dates < split, "H2>=2016": dates >= split}
    for cash_yield in (0.0, 0.02):
        print(f"\n######## assumed cash yield {cash_yield:.0%} (0% is what the simulator pays)")
        rets = {k: with_cash_yield(e, cash_yield) for k, e in runs.items()}
        h1_best = None
        for wname, mask in windows.items():
            b = summarize(bench[mask])
            print(f"\n=== {wname}: {mask.sum()} days  BENCH sharpe={b['sharpe']:.3f} cagr={b['cagr']:.2%} "
                  f"maxdd={b['max_drawdown']:.1%}")
            for k, full_r in rets.items():
                r = full_r[mask]
                s = summarize(r)
                dlo, dhi = sharpe_diff_ci(r, bench[mask])
                print(f"{k:28s} sharpe={s['sharpe']:.3f} cagr={s['cagr']:.2%} maxdd={s['max_drawdown']:.1%} "
                      f"dSharpe={s['sharpe'] - b['sharpe']:+.3f} CI=[{dlo:+.2f},{dhi:+.2f}]")
                if wname == "H1<2016" and (h1_best is None or s["sharpe"] > h1_best[1]):
                    h1_best = (k, s["sharpe"])
        k = h1_best[0]
        r, bb = rets[k][windows["H2>=2016"]], bench[windows["H2>=2016"]]
        lo, hi = sharpe_diff_ci(r, bb)
        print(f"\nSelected on H1 by Sharpe: {k}. Untouched H2: sharpe {sharpe(r):.3f} vs bench {sharpe(bb):.3f}, "
              f"dSharpe CI [{lo:+.2f},{hi:+.2f}], cagr {summarize(r)['cagr']:.2%} vs {summarize(bb)['cagr']:.2%}")


if __name__ == "__main__":
    main()
