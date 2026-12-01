"""Risk controls applied after every strategy and overlay. No strategy can bypass them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marlfin.trading.flags import FeatureDecisions


@dataclass(frozen=True)
class RiskLimits:
    max_position: float = 0.40
    max_gross: float = 1.0
    turnover_cap: float = 0.30  # sum |dw| per step, when the flag is on
    min_trade: float = 0.005  # ignore weight changes smaller than this
    dd_limit: float = 0.15
    cooldown_days: int = 20


@dataclass
class RiskState:
    peak_equity: float
    breaker_until: int | None = None


def apply_risk(
    target: np.ndarray,
    current_w: np.ndarray,
    equity: float,
    t: int,
    flags: FeatureDecisions,
    limits: RiskLimits,
    state: RiskState,
) -> tuple[np.ndarray, list[str]]:
    reasons: list[str] = []
    w = np.clip(np.nan_to_num(target, nan=0.0), 0.0, None)
    if (w > limits.max_position).any():
        w = np.minimum(w, limits.max_position)
        reasons.append("position_cap")
    if w.sum() > limits.max_gross:
        w = w * (limits.max_gross / w.sum())
        reasons.append("gross_cap")

    state.peak_equity = max(state.peak_equity, equity)
    exiting = False
    if flags.drawdown_breaker:
        if state.breaker_until is not None:
            if t < state.breaker_until:
                w, exiting = np.zeros_like(w), True
                reasons.append("breaker_active")
            else:
                state.breaker_until, state.peak_equity = None, equity
                reasons.append("breaker_rearmed")
        elif 1.0 - equity / state.peak_equity >= limits.dd_limit:
            state.breaker_until = t + limits.cooldown_days
            w, exiting = np.zeros_like(w), True
            reasons.append("breaker_tripped")
    else:
        state.breaker_until = None

    turnover = float(np.abs(w - current_w).sum())
    flat = float(current_w.sum()) < 1e-9  # building a first position is not churn
    if flags.turnover_cap and not exiting and not flat and turnover > limits.turnover_cap:
        w = current_w + (limits.turnover_cap / turnover) * (w - current_w)
        reasons.append("turnover_cap")

    small = np.abs(w - current_w) < limits.min_trade
    if small.any() and not exiting:
        w = np.where(small, current_w, w)
    return w, reasons
