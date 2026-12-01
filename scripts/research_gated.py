"""Evidence-gated allocation study: hold the benchmark unless a strategy has anytime-valid evidence of a risk-matched edge.

The gate is causal (day t uses data to t). Candidates and costs come from the production engine; switching
between the benchmark and a candidate is charged SWITCH_BPS. Nothing here is tuned on the results.
"""

from __future__ import annotations

import numpy as np
from research_walkforward import CANDIDATES, NOFLAGS

from marlfin.evaluation.metrics import sharpe, sharpe_diff_ci, summarize
from marlfin.evaluation.sequential import promotion_signal
from marlfin.trading.compare import run_backtest
from marlfin.trading.feed import load_panel
from marlfin.trading.strategies import MarketContext

SWITCH_BPS = 20.0  # round trip between the benchmark and a candidate, deliberately generous


def gated_returns(cand: np.ndarray, bench: np.ndarray, alpha: float = 0.05):
    sig = promotion_signal(cand, bench, alpha)
    held = np.concatenate([[False], sig[:-1]])  # decided at yesterday's close
    r = np.where(held, cand, bench)
    switches = np.concatenate([[False], held[1:] != held[:-1]])
    return r - switches * SWITCH_BPS / 1e4, held, int(switches.sum())


def main():
    ctx = MarketContext(load_panel("data/real")[0])
    strategies = {k: v for k, v in CANDIDATES.items() if v is not None}
    runs = {k: run_backtest(ctx, "equal_weight", 10_000, {"equal_weight": fn}, NOFLAGS)
            for k, fn in strategies.items()}  # fmt: skip
    first = next(iter(runs.values()))
    dates = np.array([c["date"] for c in first.curve[1:]])
    bench = first.bench_returns()
    wins = {"FULL": np.ones(len(dates), bool), "H1<2016": dates < "2016-01-01", "H2>=2016": dates >= "2016-01-01"}
    for alpha in (0.05, 0.20):
        print(f"\n######## gate alpha={alpha}")
        for wname, mask in wins.items():
            b = summarize(bench[mask])
            print(f"\n=== {wname}  BENCH sharpe={b['sharpe']:.3f} cagr={b['cagr']:.2%} maxdd={b['max_drawdown']:.1%}")
            for k, e in runs.items():
                r, held, nsw = gated_returns(e.returns(), bench, alpha)
                rm, hm = r[mask], held[mask]
                s = summarize(rm)
                lo, hi = sharpe_diff_ci(rm, bench[mask])
                print(f"{k:28s} gated sharpe={s['sharpe']:.3f} cagr={s['cagr']:.2%} maxdd={s['max_drawdown']:.1%} "
                      f"dSharpe={sharpe(rm) - sharpe(bench[mask]):+.3f} CI=[{lo:+.2f},{hi:+.2f}] "
                      f"in_strategy={hm.mean():.0%} switches={nsw}")


if __name__ == "__main__":
    main()
