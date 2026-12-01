"""Evidence for the default strategy: run every strategy through the same engine and compare to buy-and-hold equal weight.

A strategy is only called better when the paired bootstrap CI of its active-return Sharpe is above zero
AND its Deflated Sharpe (deflated by the number of strategies tried) exceeds 0.95.
"""

from __future__ import annotations

import numpy as np

from marlfin.evaluation.metrics import (
    deflated_sharpe,
    sharpe,
    sharpe_diff_ci,
    stationary_bootstrap_ci,
    summarize,
)
from marlfin.trading.engine import TradingEngine
from marlfin.trading.flags import build_flags
from marlfin.trading.risk import RiskLimits
from marlfin.trading.strategies import MarketContext


def run_backtest(
    ctx: MarketContext,
    strategy: str,
    days: int,
    strategies: dict,
    overrides: str = "",
    limits: RiskLimits | None = None,
    cost_bps: float = 5.0,
    slippage_bps: float = 5.0,
) -> TradingEngine:
    flags = build_flags(f"strategy.active={strategy}" + ("," + overrides if overrides else ""))
    eng = TradingEngine(ctx.clone(), flags, limits, replay_days=days, strategies=strategies,
                        cost_bps=cost_bps, slippage_bps=slippage_bps)  # fmt: skip
    while eng.step()["status"] == "ok":
        pass
    return eng


def compare(
    ctx: MarketContext,
    days: int,
    strategies: dict,
    overrides: str = "",
    limits: RiskLimits | None = None,
    note: dict[str, str] | None = None,
) -> dict:
    note = note or {}
    runs = {n: run_backtest(ctx, n, days, strategies, overrides, limits) for n in strategies}
    first = next(iter(runs.values()))
    rb = first.bench_returns()
    sr_per_period = np.array([sharpe(r.returns(), periods=1) for r in runs.values()])
    var = float(np.var(sr_per_period, ddof=1)) if len(sr_per_period) > 1 else 0.0
    rows = []
    for name, eng in runs.items():
        r = eng.returns()
        s = summarize(r)
        active = r - rb
        lo, hi = stationary_bootstrap_ci(active, sharpe)
        dsr = deflated_sharpe(r, len(runs), var)
        proven = bool(lo > 0 and dsr > 0.95)
        d_lo, d_hi = sharpe_diff_ci(r, rb)
        s.update({
            "strategy": name, "total_return": float(eng.curve[-1]["equity"] / eng.broker.initial_cash - 1),
            "fees": float(eng.broker.total_fees), "active_ir": sharpe(active),
            "active_ir_ci_lo": lo, "active_ir_ci_hi": hi, "dsr": dsr, "proven_better": proven,
            "sharpe_diff": sharpe(r) - sharpe(rb), "sharpe_diff_ci_lo": d_lo, "sharpe_diff_ci_hi": d_hi,
            "proven_risk_adjusted": bool(d_lo > 0 and dsr > 0.95),
            "caveat": note.get(name, ""),
        })  # fmt: skip
        rows.append(s)
    bench = summarize(rb)
    bench["strategy"] = "benchmark_buy_hold_equal_weight"
    return {
        "start": first.curve[0]["date"], "end": first.curve[-1]["date"], "days": len(rb),
        "n_trials": len(runs), "benchmark": bench, "results": rows,
        "rule": "proven_better: active-return Sharpe CI lower bound > 0 and DSR > 0.95 (beats on return). "
                "proven_risk_adjusted: paired Sharpe-difference CI lower bound > 0 and DSR > 0.95.",
    }  # fmt: skip
