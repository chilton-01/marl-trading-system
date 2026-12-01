"""Assemble per-fold MarketData: causal features, forward returns, train-only regime model."""

from __future__ import annotations

import numpy as np

from marlfin.config import RunConfig
from marlfin.data.features import build_features, usable_start
from marlfin.data.panel import MarketPanel
from marlfin.data.splits import Fold
from marlfin.env.trading_env import MarketData
from marlfin.regime.hmm import RegimeDetector, market_regime_features


class PanelContext:
    """Fold-independent precomputation (all of it causal)."""

    def __init__(self, panel: MarketPanel):
        self.panel = panel
        self.features = build_features(panel)
        self.regime_x = market_regime_features(panel)
        self.start = usable_start(self.features)
        c = panel.close.to_numpy()
        fwd = np.full_like(c, np.nan)
        fwd[:-1] = c[1:] / c[:-1] - 1.0
        self.fwd_returns = fwd
        self.dates = panel.close.index.to_numpy()


def build_fold_data(ctx: PanelContext, fold: Fold, cfg: RunConfig, seed: int = 0) -> MarketData:
    k = cfg.n_regimes
    t = ctx.features.shape[0]
    if cfg.regime_mode == "none":
        regime = np.zeros((t, k))
    else:
        det = RegimeDetector(k, seed=seed).fit(ctx.regime_x[fold.train[0] : fold.train[1]])
        regime = det.filter_probs(ctx.regime_x)
        if cfg.regime_mode == "shuffled":  # control: same marginal, no temporal information
            regime = regime[np.random.default_rng(seed).permutation(t)]
    return MarketData(ctx.features, ctx.fwd_returns, regime, ctx.dates)
