import numpy as np
import pytest

from marlfin.config import EnvConfig, PPOConfig, RunConfig, SplitConfig
from marlfin.data.features import build_features, usable_start
from marlfin.data.panel import MarketPanel, synthetic_panel
from marlfin.data.splits import walk_forward_folds
from marlfin.env.trading_env import PortfolioEnv
from marlfin.evaluation import metrics
from marlfin.evaluation.baselines import (
    cash_policy,
    equal_weight_buy_hold,
    equal_weight_rebalanced,
    rollout,
)  # fmt: skip
from marlfin.pipeline import PanelContext, build_fold_data
from marlfin.regime.hmm import RegimeDetector, market_regime_features
from marlfin.rl.mappo import MAPPO, dims_from_env


@pytest.fixture(scope="module")
def synth():
    panel, regime = synthetic_panel(n_assets=4, n_days=1500, seed=1)
    return panel, regime


@pytest.fixture(scope="module")
def ctx(synth):
    return PanelContext(synth[0])


def _perturb_future(panel: MarketPanel, cut: int) -> MarketPanel:
    close = panel.close.copy()
    close.iloc[cut:] *= 1.5  # tamper with everything from `cut` on
    return MarketPanel(close, panel.high.copy(), panel.low.copy(), panel.volume.copy())


def test_features_are_causal(synth):
    panel, _ = synth
    cut = 900
    f1 = build_features(panel)
    f2 = build_features(_perturb_future(panel, cut))
    np.testing.assert_allclose(f1[:cut], f2[:cut], equal_nan=True)


def test_features_finite_after_warmup(ctx):
    start = usable_start(ctx.features)
    assert start < 400
    assert np.isfinite(ctx.features[start:]).all()


def test_regime_filter_is_causal_and_beats_chance(synth, ctx):
    panel, true_regime = synth
    x = ctx.regime_x
    det = RegimeDetector(3, seed=0).fit(x[:900])
    full = det.filter_probs(x)
    prefix = det.filter_probs(x[:1000])
    np.testing.assert_allclose(full[:1000], prefix, atol=1e-9)  # no look-ahead
    np.testing.assert_allclose(full.sum(1), 1.0, atol=1e-6)
    # The stressed (high-vol) regime must be identifiable out-of-sample; sideways vs bull differ
    # only by a small drift and are not expected to be separable from daily data.
    pred_bear = full[900:].argmax(1) == 0
    true_bear = true_regime[900:] == 0
    assert (pred_bear == true_bear).mean() > 0.7
    assert pred_bear[true_bear].mean() > 0.5  # recall


def test_walk_forward_no_overlap():
    cfg = SplitConfig(train_days=300, val_days=50, test_days=50, step_days=50, embargo_days=5)
    folds = walk_forward_folds(1000, cfg)
    for f in folds:
        assert f.train[1] + cfg.embargo_days <= f.val[0]
        assert f.val[1] + cfg.embargo_days <= f.test[0]
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.test[1] <= b.test[0]  # test spans never overlap


def _env(ctx, **kw):
    cfg = RunConfig()
    fold = walk_forward_folds(ctx.features.shape[0], cfg.split, ctx.start)[0]
    data = build_fold_data(ctx, fold, cfg)
    env_cfg = EnvConfig(**kw)
    return PortfolioEnv(data, fold.test, env_cfg, random_start=False), data, fold


def test_env_accounting_matches_manual(ctx):
    env, data, fold = _env(ctx, cost_bps=10.0, risk_free_annual=0.0)
    obs, _ = env.reset()
    n = env.n_assets
    w = np.full(n, 1.0 / n)
    t0 = env.t
    _, _, _, _, _ = env.step(w)
    expected = 1 + w @ data.fwd_returns[t0] - 10e-4 * np.abs(w).sum()
    assert env.nav == pytest.approx(env.cfg.initial_nav * expected)


def test_cash_earns_risk_free_and_pays_no_cost(ctx):
    env, _, _ = _env(ctx, risk_free_annual=0.05)
    res = rollout(env, cash_policy)
    daily = 1.05 ** (1 / 252) - 1
    np.testing.assert_allclose(res.returns, daily, atol=1e-12)
    assert res.turnover.sum() == 0


def test_buy_hold_trades_only_once_and_never_levers(ctx):
    env, _, _ = _env(ctx)
    res = rollout(env, equal_weight_buy_hold)
    assert res.turnover[0] == pytest.approx(1.0)
    assert res.turnover[1:].sum() < 1e-9
    assert (res.exposure <= 1.0 + 1e-9).all()


def test_rebalanced_pays_more_cost_than_buy_hold(ctx):
    env, _, _ = _env(ctx)
    assert rollout(env, equal_weight_rebalanced).cost.sum() > rollout(env, equal_weight_buy_hold).cost.sum()


def test_env_clips_leverage(ctx):
    env, _, _ = _env(ctx)
    env.reset()
    env.step(np.ones(env.n_assets) * 5)
    assert env.log["exposure"][-1] <= env.cfg.max_gross + 1e-9


def test_metrics_known_values():
    r = np.array([0.1, -0.1, 0.1, -0.1])
    assert metrics.max_drawdown(r) == pytest.approx(1 - 0.9801 / 1.1)  # peak 1.1, trough 0.9801
    assert metrics.sharpe(np.zeros(10)) == 0.0
    rng = np.random.default_rng(0)
    good = rng.normal(0.002, 0.01, 1000)
    assert metrics.probabilistic_sharpe(good) > 0.95
    lo, hi = metrics.stationary_bootstrap_ci(good, n_boot=200)
    assert lo < metrics.sharpe(good) < hi
    # deflation: many trials make the same Sharpe less impressive
    assert metrics.deflated_sharpe(good, 100, 0.0001) < metrics.probabilistic_sharpe(good)


def test_mappo_smoke_trains_and_roundtrips(ctx, tmp_path):
    cfg = RunConfig(ppo=PPOConfig(iterations=2, rollout_steps=128, minibatch=64, epochs=2, eval_every=1))
    fold = walk_forward_folds(ctx.features.shape[0], cfg.split, ctx.start)[0]
    data = build_fold_data(ctx, fold, cfg)
    tr = PortfolioEnv(data, (ctx.start, fold.train[1]), cfg.env, True, 0)
    va = PortfolioEnv(data, fold.val, cfg.env, False)
    agent = MAPPO(dims_from_env(tr), cfg.ppo, seed=0)
    hist = agent.train(tr, va)
    assert len(hist) == 2 and np.isfinite(hist[-1]["policy_loss"])

    te = PortfolioEnv(data, fold.test, cfg.env, False)
    res = rollout(te, agent.policy())
    assert (res.exposure <= 1.0 + 1e-9).all() and np.isfinite(res.returns).all()

    path = tmp_path / "m.pt"
    agent.save(path)
    again = MAPPO.load(path, cfg.ppo)
    res2 = rollout(te, again.policy())
    np.testing.assert_allclose(res.returns, res2.returns, atol=1e-6)


def test_market_regime_features_shape(synth):
    x = market_regime_features(synth[0])
    assert x.shape == (synth[0].n_days, 3)
