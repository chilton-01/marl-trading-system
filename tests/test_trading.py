from datetime import date

import numpy as np
import pytest

from marlfin.data.panel import synthetic_panel
from marlfin.trading.broker import PaperBroker
from marlfin.trading.engine import TradingEngine
from marlfin.trading.flags import FlagError, build_flags, load_definitions, parse_overrides
from marlfin.trading.risk import RiskLimits, RiskState, apply_risk
from marlfin.trading.strategies import (
    STRATEGIES,
    Account,
    MarketContext,
    hrp_weights,
)


@pytest.fixture(scope="module")
def ctx():
    return MarketContext(synthetic_panel(5, 900, 3)[0])


def engine(ctx, overrides="", **kw):
    return TradingEngine(ctx.clone(), build_flags(overrides), replay_days=kw.pop("days", 120), **kw)


# ---------------------------------------------------------------- flags
def test_flag_defaults_are_conservative():
    f = build_flags()
    assert f.strategy == "equal_weight"
    assert f.drawdown_breaker and f.turnover_cap
    assert not (f.kill_switch or f.live_feed or f.llm_briefing or f.llm_research_agent
                or f.vol_target or f.regime_filter)  # fmt: skip
    assert f.require_human_approval


def test_override_parsing_and_validation():
    assert parse_overrides("a=true, b = hrp") == {"a": "true", "b": "hrp"}
    assert build_flags("strategy.active=hrp,overlay.vol_target=on").vol_target
    with pytest.raises(FlagError):
        build_flags("strategy.active=nonsense")
    with pytest.raises(KeyError):
        build_flags("no.such.flag=true")


def test_locked_flag_cannot_change_and_changes_are_audited(tmp_path):
    f = build_flags("llm.require_human_approval=false", tmp_path / "s.json")
    assert f.require_human_approval  # startup override ignored for locked flags
    with pytest.raises(FlagError):
        f.store.set("llm.require_human_approval", False, "x")
    f.store.set("engine.kill_switch", True, "alice")
    assert f.store.audit()[-1]["actor"] == "alice" and f.store.audit()[-1]["new"] is True
    assert build_flags("", tmp_path / "s.json").kill_switch  # persisted across restart


def test_no_expired_flags():
    store = build_flags().store
    assert store.expired(date.today()) == [], "remove or renew expired flags"
    assert all(d.expires for d in load_definitions().values() if d.category in ("release", "experiment"))


@pytest.mark.parametrize("overrides", [
    "", "overlay.vol_target=true", "overlay.regime_filter=true", "risk.drawdown_breaker=false",
    "risk.turnover_cap=false", "strategy.active=hrp",
    "strategy.active=momentum_trend,overlay.vol_target=true,overlay.regime_filter=true",
])  # fmt: skip
def test_flag_combinations_run_cleanly(ctx, overrides):
    e = engine(ctx, overrides)
    for _ in range(40):
        assert e.step()["status"] == "ok"
    s = e.state()
    assert np.isfinite(s["equity"]) and s["cash"] >= -1e-6
    assert sum(p["weight"] for p in s["positions"]) <= 1.0 + 1e-6


# ---------------------------------------------------------------- strategies
@pytest.mark.parametrize("name", sorted(STRATEGIES))
def test_strategy_weights_valid(ctx, name):
    w = STRATEGIES[name](ctx, 400, Account(w=np.zeros(ctx.n_assets)))
    assert (w >= 0).all() and w.sum() <= 1.0 + 1e-9


def test_strategies_ignore_the_future(ctx):
    mutated = ctx.clone()
    mutated.close = ctx.close.copy()
    mutated.close[401:] *= 1.0 + np.random.default_rng(0).normal(0, 0.2, mutated.close[401:].shape)
    acct = Account(w=np.zeros(ctx.n_assets))
    for name, fn in STRATEGIES.items():
        np.testing.assert_allclose(fn(ctx, 400, acct), fn(mutated, 400, acct), err_msg=name)


def test_hrp_sanity():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, 500)
    r = np.column_stack([base + rng.normal(0, 0.002, 500), base + rng.normal(0, 0.002, 500),
                         rng.normal(0, 0.005, 500), rng.normal(0, 0.02, 500)])  # fmt: skip
    w = hrp_weights(np.cov(r, rowvar=False))
    assert abs(w.sum() - 1) < 1e-9 and (w > 0).all()
    assert w[2] > w[3]  # the lower-volatility independent asset gets more weight


# ---------------------------------------------------------------- risk
def _risk(target, w, equity, t, flags, state, limits=None):
    limits = limits or RiskLimits()
    return apply_risk(np.array(target, float), np.array(w, float), equity, t, flags, limits, state)


def test_position_and_gross_caps():
    f = build_flags("risk.turnover_cap=false")
    out, why = _risk([0.9, 0.9, 0.0], [0, 0, 0], 100, 0, f, RiskState(100))
    assert out.max() <= 0.40 + 1e-12 and out.sum() <= 1.0 + 1e-12 and "position_cap" in why


def test_turnover_cap():
    f = build_flags()
    out, why = _risk([0.4, 0.4, 0.2], [0.5, 0, 0], 100, 0, f, RiskState(100))
    assert np.abs(out - [0.5, 0, 0]).sum() <= 0.30 + 1e-9 and "turnover_cap" in why


def test_first_deployment_from_cash_is_not_throttled():
    out, why = _risk([0.4, 0.4, 0.2], [0, 0, 0], 100, 0, build_flags(), RiskState(100))
    assert out.sum() == pytest.approx(1.0) and "turnover_cap" not in why


def test_drawdown_breaker_trips_and_rearms():
    f, st = build_flags(), RiskState(100)
    _risk([0.3, 0.3, 0.3], [0.3, 0.3, 0.3], 100, 0, f, st)
    out, why = _risk([0.3, 0.3, 0.3], [0.3, 0.3, 0.3], 80, 1, f, st)
    assert "breaker_tripped" in why and out.sum() == 0.0  # exit is not slowed by the turnover cap
    out, why = _risk([0.3, 0.3, 0.3], [0, 0, 0], 80, 5, f, st)
    assert "breaker_active" in why and out.sum() == 0.0
    out, why = _risk([0.3, 0.3, 0.3], [0, 0, 0], 80, 30, f, st)
    assert "breaker_rearmed" in why


# ---------------------------------------------------------------- broker
def test_broker_invariants_and_fees():
    b = PaperBroker(["A", "B"], cash=1000.0, cost_bps=10, slippage_bps=0)
    px = np.array([10.0, 20.0])
    fills = b.rebalance(px, np.array([0.5, 0.5]), "d1")
    assert len(fills) == 2 and b.cash >= -1e-9
    assert b.equity(px) == pytest.approx(1000.0 - b.total_fees)
    assert b.total_fees == pytest.approx(1000 / 1.001 * 0.001)  # buys are sized to include the fee
    b.rebalance(px, np.zeros(2), "d2")
    assert b.shares.sum() == pytest.approx(0.0) and b.cash == pytest.approx(b.equity(px))
    assert (b.shares >= -1e-12).all()


def test_broker_never_overspends():
    b = PaperBroker(["A"], cash=100.0, cost_bps=100, slippage_bps=100)
    b.rebalance(np.array([5.0]), np.array([1.0]), "d")
    assert b.cash >= -1e-9


# ---------------------------------------------------------------- engine
def test_orders_fill_on_the_bar_after_the_decision(ctx):
    e = engine(ctx)
    assert e.broker.ledger == [] and e.pending is not None  # decided at start, nothing filled yet
    e.step()
    assert len(e.broker.ledger) > 0
    assert all(f["ts"] == e.curve[1]["date"] for f in e.broker.ledger)


def test_replay_is_deterministic(ctx):
    a, b = engine(ctx, "strategy.active=hrp"), engine(ctx, "strategy.active=hrp")
    for _ in range(60):
        a.step(), b.step()
    assert [c["equity"] for c in a.curve] == [c["equity"] for c in b.curve]


def test_reset_replays_identically(ctx):
    e = engine(ctx, "strategy.active=inverse_vol")
    for _ in range(30):
        e.step()
    first = [c["equity"] for c in e.curve]
    e.reset()
    for _ in range(30):
        e.step()
    assert first == [c["equity"] for c in e.curve]


def test_flags_change_behaviour_at_runtime(ctx):
    e = engine(ctx)
    for _ in range(5):
        e.step()
    assert e.curve[-1]["strategy"] == "equal_weight"
    e.flags.store.set("strategy.active", "hrp", "t")
    e.step()
    assert e.curve[-1]["strategy"] == "hrp"
    n = len(e.broker.ledger)
    e.flags.store.set("engine.kill_switch", True, "t")
    e.pending = None
    for _ in range(5):
        e.step()
    assert len(e.broker.ledger) == n and "kill_switch" in e.curve[-1]["reasons"]
    assert any(c["strategy"] for c in e.curve)


def test_unavailable_strategy_falls_back_loudly(ctx):
    e = engine(ctx, "strategy.active=marl_mappo")
    e.step()
    assert e.curve[-1]["strategy"] == "equal_weight"
    assert any(ev["kind"] == "strategy_unavailable" for ev in e.events)


def test_failing_strategy_does_not_crash(ctx):
    def boom(*_a):
        raise RuntimeError("x")

    e = TradingEngine(ctx.clone(), build_flags("strategy.active=hrp"), replay_days=50,
                      strategies={**STRATEGIES, "hrp": boom})  # fmt: skip
    e.step()
    assert e.curve[-1]["strategy"] == "equal_weight"
    assert any(ev["kind"] == "strategy_error" for ev in e.events)


def test_end_of_data(ctx):
    e = engine(ctx, days=10)
    results = [e.step()["status"] for _ in range(12)]
    assert results[:10] == ["ok"] * 10 and results[10] == "end_of_data"


def test_live_feed_appends_bars_only_when_flag_on(ctx):
    class Feed:
        def __init__(self):
            self.calls = 0

        def extend(self, panel):
            self.calls += 1
            idx = panel.close.index[-1] + np.timedelta64(1, "D")
            import pandas as pd

            from marlfin.data.panel import MarketPanel

            def add(df):
                return pd.concat([df, df.iloc[[-1]].set_axis([idx])])

            return MarketPanel(add(panel.close), add(panel.high), add(panel.low), add(panel.volume))

    feed = Feed()
    e = TradingEngine(ctx.clone(), build_flags(), live_feed=feed, replay_days=5)
    for _ in range(6):
        e.step()
    assert feed.calls == 0  # flag off: replay data only
    e.flags.store.set("feed.live", True, "t")
    n = e.ctx.n_days
    assert e.step()["status"] == "ok" and e.ctx.n_days == n + 1 and feed.calls == 1


def test_benchmark_enters_on_the_same_bar_as_the_book(ctx):
    e = engine(ctx)
    assert e.curve[0]["bench"] == e.bench.initial_cash and e.bench.ledger == []
    e.step()
    assert {f["ts"] for f in e.bench.ledger} == {f["ts"] for f in e.broker.ledger}


def test_equal_weight_tracks_the_benchmark_closely_when_costs_are_zero(ctx):
    e = engine(ctx, "risk.drawdown_breaker=false", days=200, cost_bps=0.0, slippage_bps=0.0)
    while e.step()["status"] == "ok":
        pass
    assert e.curve[-1]["equity"] == pytest.approx(e.curve[-1]["bench"], rel=0.02)


def test_sharpe_diff_ci_detects_a_real_edge_and_not_noise():
    from marlfin.evaluation.metrics import sharpe_diff_ci

    rng = np.random.default_rng(1)
    b = rng.normal(0.0003, 0.01, 3000)
    lo, hi = sharpe_diff_ci(b + 0.0008, b)
    assert lo > 0
    lo, hi = sharpe_diff_ci(rng.normal(0.0003, 0.01, 3000), b)
    assert lo < 0 < hi