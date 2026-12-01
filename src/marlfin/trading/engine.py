"""The single path from data to orders. Backtest, replay and live all go through `TradingEngine.step()`.

Timing: targets decided at the close of day t are filled at the close of day t+1 (no same-bar fill).
"""

from __future__ import annotations

import re
import threading
from collections import deque
from pathlib import Path

import numpy as np

from marlfin.config import SplitConfig
from marlfin.data.features import usable_start
from marlfin.data.splits import walk_forward_folds
from marlfin.trading.broker import PaperBroker
from marlfin.trading.feed import YahooLiveFeed
from marlfin.trading.flags import FeatureDecisions
from marlfin.trading.risk import RiskLimits, RiskState, apply_risk
from marlfin.trading.strategies import (
    STRATEGIES,
    Account,
    MarketContext,
    MarlStrategy,
    regime_filter,
    vol_target,
)

FALLBACK = "equal_weight"


def marl_oos_start(ctx: MarketContext, checkpoint: str | Path) -> str | None:
    """First date that is out of sample for the checkpoint (after its fold's validation span)."""
    m = re.search(r"fold(\d+)", Path(checkpoint).name)
    if not m:
        return None
    try:
        folds = walk_forward_folds(ctx.n_days, SplitConfig(), start=usable_start(ctx.features))
        return str(ctx.dates[folds[int(m.group(1))].test[0]])[:10]
    except (ValueError, IndexError):
        return None


class TradingEngine:
    def __init__(
        self,
        ctx: MarketContext,
        flags: FeatureDecisions,
        limits: RiskLimits | None = None,
        live_feed: YahooLiveFeed | None = None,
        marl_checkpoint: str | Path | None = None,
        replay_days: int = 250,
        cash: float = 100_000.0,
        cost_bps: float = 5.0,
        slippage_bps: float = 5.0,
        strategies: dict | None = None,
    ):
        self.ctx, self.flags = ctx, flags
        self.limits = limits or RiskLimits()
        self.live_feed = live_feed
        self.replay_days = replay_days
        self.broker = PaperBroker(ctx.symbols, cash, cost_bps, slippage_bps)
        self.bench = PaperBroker(ctx.symbols, cash, cost_bps, slippage_bps)
        self._lock = threading.RLock()
        self.strategies = dict(strategies) if strategies is not None else dict(STRATEGIES)
        self.marl_note: str | None = None
        self._w_before = np.zeros(ctx.n_assets)
        if strategies is None and marl_checkpoint and Path(marl_checkpoint).exists():
            try:
                self.strategies["marl_mappo"] = MarlStrategy(marl_checkpoint)
                oos = marl_oos_start(ctx, marl_checkpoint)
                self.marl_note = (
                    "Experimental, unproven. Checkpoint was trained on earlier history"
                    + (f"; dates before {oos} are in-sample." if oos else ".")
                )
            except Exception as e:  # a bad checkpoint must not stop the engine
                self.marl_note = f"checkpoint failed to load: {type(e).__name__}"
        self.events: deque[dict] = deque(maxlen=300)
        self.reset()

    # ----------------------------------------------------------------- lifecycle
    def reset(self, replay_days: int | None = None) -> None:
        with self._lock:
            if replay_days is not None:
                self.replay_days = replay_days
            self.broker.reset()
            self.bench.reset()
            self.risk = RiskState(peak_equity=self.broker.initial_cash)
            self.pending: np.ndarray | None = None
            self._bench_pending: np.ndarray | None = np.full(self.ctx.n_assets, 1.0 / self.ctx.n_assets)
            self.curve: list[dict] = []
            self.last_turnover = 0.0
            self.last_reasons: list[str] = []
            self.last_strategy = self.flags.strategy
            warm = usable_start(self.ctx.features)
            self.start = max(warm, self.ctx.n_days - 1 - self.replay_days)
            self.t = self.start
            self._observe(self.t, first=True)
            self._event("reset", f"replay from {self._date(self.t)}")

    def _date(self, t: int) -> str:
        return str(self.ctx.dates[t])[:10]

    def _event(self, kind: str, msg: str) -> None:
        self.events.append({"date": self._date(self.t), "kind": kind, "msg": msg})

    @property
    def last_index(self) -> int:
        return self.ctx.n_days - 1

    # ---------------------------------------------------------------------- step
    def step(self) -> dict:
        with self._lock:
            if self.t >= self.last_index:
                if self.flags.live_feed and self.live_feed is not None:
                    self.poll()
                if self.t >= self.last_index:
                    return {"status": "end_of_data", "date": self._date(self.t)}
            self.t += 1
            self._observe(self.t)
            return {"status": "ok", **self.curve[-1]}

    def poll(self) -> int:
        """Append newly published bars from the live feed. Returns the number of new rows."""
        with self._lock:
            if self.live_feed is None:
                return 0
            try:
                new = self.live_feed.extend(self.ctx.panel)
            except Exception as e:  # network failures are routine; keep running on replay data
                self._event("feed_error", type(e).__name__)
                return 0
            if new is None:
                return 0
            n = new.n_days - self.ctx.n_days
            self.ctx.set_panel(new)
            self._event("feed", f"{n} new bar(s) to {self._date(self.ctx.n_days - 1)}")
            return n

    def flatten(self, actor: str) -> None:
        with self._lock:
            prices = self.ctx.close[self.t]
            self.broker.rebalance(prices, np.zeros(self.ctx.n_assets), self._date(self.t))
            self.pending = None
            self._event("flatten", f"by {actor}")

    # ------------------------------------------------------------------- internals
    def _observe(self, t: int, first: bool = False) -> None:
        prices = self.ctx.close[t]
        ts = self._date(t)
        fills: list[dict] = []
        if not first and self._bench_pending is not None:  # same next-close entry as the book
            self.bench.rebalance(prices, self._bench_pending, ts)
            self._bench_pending = None
        if self.pending is not None and not self.flags.kill_switch:
            fills = self.broker.rebalance(prices, self.pending, ts)
            self.last_turnover = float(np.abs(self.pending - self._w_before).sum())
        self.pending = None

        equity = self.broker.equity(prices)
        w = self.broker.weights(prices)
        dd = 1.0 - equity / max(self.risk.peak_equity, equity)
        name = self.flags.strategy
        reasons: list[str] = []
        if self.flags.kill_switch:
            reasons.append("kill_switch")
        else:
            if name not in self.strategies:
                self._event("strategy_unavailable", f"{name} -> {FALLBACK}")
                name = FALLBACK
            acct = Account(w=w, drawdown=dd, last_turnover=self.last_turnover)
            try:
                target = np.asarray(self.strategies[name](self.ctx, t, acct), dtype=float)
            except Exception as e:  # a failing strategy falls back to the benchmark, loudly
                self._event("strategy_error", f"{name}: {type(e).__name__}: {e}")
                name, target = FALLBACK, STRATEGIES[FALLBACK](self.ctx, t, acct)
            if self.flags.vol_target:
                target = vol_target(target, self.ctx, t)
            if self.flags.regime_filter:
                target = regime_filter(target, self.ctx, t)
            final, reasons = apply_risk(target, w, equity, t, self.flags, self.limits, self.risk)
            if np.abs(final - w).max() > 1e-9:
                self.pending, self._w_before = final, w
        self.last_reasons, self.last_strategy = reasons, name
        self.curve.append({
            "date": ts, "equity": equity, "bench": self.bench.equity(prices),
            "strategy": name, "weights": [float(x) for x in w],
            "cash": float(self.broker.cash), "fills": len(fills),
            "reasons": reasons, "fees": float(self.broker.total_fees),
        })  # fmt: skip
        for r in reasons:
            self._event("risk", r)

    # ------------------------------------------------------------------ read models
    def state(self) -> dict:
        with self._lock:
            t = self.t
            prices = self.ctx.close[t]
            cur = self.curve[-1]
            return {
                "date": self._date(t), "cursor": t, "last_index": self.last_index,
                "start_date": self._date(self.start),
                "strategy": self.last_strategy, "equity": cur["equity"], "bench": cur["bench"],
                "cash": cur["cash"], "fees": cur["fees"],
                "return_pct": 100 * (cur["equity"] / self.broker.initial_cash - 1),
                "bench_return_pct": 100 * (cur["bench"] / self.bench.initial_cash - 1),
                "drawdown_pct": 100 * (1 - cur["equity"] / max(c["equity"] for c in self.curve)),
                "positions": self.broker.positions(prices),
                "pending": (None if self.pending is None else
                            dict(zip(self.ctx.symbols, map(float, self.pending), strict=True))),
                "reasons": cur["reasons"],
                "breaker_until": (None if self.risk.breaker_until is None
                                  else self._date(min(self.risk.breaker_until, self.last_index))),
                "kill_switch": self.flags.kill_switch,
                "available_strategies": sorted(self.strategies),
                "marl_note": self.marl_note,
                "symbols": self.ctx.symbols,
            }  # fmt: skip

    def equity_curve(self, limit: int = 1000) -> list[dict]:
        with self._lock:
            return [{k: c[k] for k in ("date", "equity", "bench", "strategy")}
                    for c in self.curve[-limit:]]  # fmt: skip

    def orders(self, limit: int = 100) -> list[dict]:
        with self._lock:
            return self.broker.ledger[-limit:]

    def returns(self) -> np.ndarray:
        with self._lock:
            e = np.array([c["equity"] for c in self.curve])
        return e[1:] / e[:-1] - 1.0

    def bench_returns(self) -> np.ndarray:
        with self._lock:
            e = np.array([c["bench"] for c in self.curve])
        return e[1:] / e[:-1] - 1.0
