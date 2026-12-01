"""Strategies and overlays. Pure functions of data up to day t: no I/O, no hidden state.

Every strategy returns long-only target weights that sum to at most 1 (the remainder is cash).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from marlfin.data.features import build_features
from marlfin.data.panel import MarketPanel
from marlfin.regime.hmm import RegimeDetector, market_regime_features

VOL_WINDOW = 60
COV_WINDOW = 252
TREND_WINDOW = 200
ANN = 252


@dataclass
class Account:
    """What a strategy may know about the book at decision time."""

    w: np.ndarray
    drawdown: float = 0.0
    last_turnover: float = 0.0


class MarketContext:
    """Full panel plus causal derived data. Rows after the decision day are never read."""

    def __init__(self, panel: MarketPanel, regime_fit_frac: float = 0.7):
        self._detector: RegimeDetector | None = None
        self._fit_rows = 0
        self._frac = regime_fit_frac
        self.set_panel(panel)

    def set_panel(self, panel: MarketPanel) -> None:
        self.panel = panel
        self.symbols = panel.symbols
        self.close = panel.close.to_numpy()
        self.dates = panel.close.index
        self._features: np.ndarray | None = None
        self._regime: np.ndarray | None = None

    def clone(self) -> MarketContext:
        """Independent view for backtests; cached arrays are replaced, never mutated, so sharing is safe."""
        _ = self.regime  # fit once before sharing the detector
        c = MarketContext.__new__(MarketContext)
        c.__dict__.update(self.__dict__)
        return c

    @property
    def n_assets(self) -> int:
        return self.close.shape[1]

    @property
    def n_days(self) -> int:
        return self.close.shape[0]

    @property
    def features(self) -> np.ndarray:
        if self._features is None:
            self._features = build_features(self.panel)
        return self._features

    @property
    def regime(self) -> np.ndarray:
        """Causal state probabilities (T, 3). The HMM is fit once on the first rows, never refit."""
        if self._regime is None:
            x = market_regime_features(self.panel)
            if self._detector is None:
                self._fit_rows = int(self._frac * len(x))
                try:
                    self._detector = RegimeDetector(3, seed=0).fit(x[: self._fit_rows])
                except ValueError:
                    self._detector = None
            if self._detector is None:
                self._regime = np.tile([0.0, 1.0, 0.0], (len(x), 1))
            else:
                self._regime = self._detector.filter_probs(x)
        return self._regime

    def returns(self, t: int, window: int) -> np.ndarray:
        """Simple returns for rows t-window+1..t (fewer if history is short)."""
        lo = max(1, t - window + 1)
        c = self.close
        return c[lo : t + 1] / c[lo - 1 : t] - 1.0


def _normalize(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if s > 0 else w


def equal_weight(ctx: MarketContext, t: int, acct: Account) -> np.ndarray:
    return np.full(ctx.n_assets, 1.0 / ctx.n_assets)


def _inv_vol(ctx: MarketContext, t: int) -> np.ndarray:
    r = ctx.returns(t, VOL_WINDOW)
    if len(r) < 20:
        return np.full(ctx.n_assets, 1.0 / ctx.n_assets)
    sd = r.std(axis=0, ddof=1)
    return _normalize(1.0 / np.maximum(sd, 1e-8))


def inverse_vol(ctx: MarketContext, t: int, acct: Account) -> np.ndarray:
    return _inv_vol(ctx, t)


def hrp_weights(cov: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado 2016): cluster, quasi-diagonalise, bisect by inverse variance."""
    n = cov.shape[0]
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    dist = np.sqrt((1.0 - corr) / 2.0)
    np.fill_diagonal(dist, 0.0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), method="single")))

    def cluster_var(items: list[int]) -> float:
        sub = cov[np.ix_(items, items)]
        ivp = _normalize(1.0 / np.diag(sub))
        return float(ivp @ sub @ ivp)

    w = np.ones(n)
    clusters = [order]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) > 1:
                h = len(c) // 2
                nxt += [c[:h], c[h:]]
        clusters = nxt
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = cluster_var(c0), cluster_var(c1)
            a = 1.0 - v0 / (v0 + v1)
            w[c0] *= a
            w[c1] *= 1.0 - a
    return w / w.sum()


def hrp(ctx: MarketContext, t: int, acct: Account) -> np.ndarray:
    r = ctx.returns(t, COV_WINDOW)
    if len(r) < 120:
        return _inv_vol(ctx, t)
    return hrp_weights(np.cov(r, rowvar=False))


def momentum_trend(ctx: MarketContext, t: int, acct: Account) -> np.ndarray:
    """Inverse-vol weights, but an asset below its 200-day average gets nothing (its share is cash)."""
    base = _inv_vol(ctx, t)
    if t < TREND_WINDOW:
        return base
    sma = ctx.close[t - TREND_WINDOW + 1 : t + 1].mean(axis=0)
    return base * (ctx.close[t] > sma)


class MarlStrategy:
    """Loads a trained MAPPO checkpoint. Experimental: unproven against the benchmark."""

    def __init__(self, checkpoint: str | Path):
        from marlfin.config import PPOConfig
        from marlfin.rl.mappo import MAPPO

        self.model = MAPPO.load(checkpoint, PPOConfig())
        self.model.actors.eval()
        self.checkpoint = str(checkpoint)

    def __call__(self, ctx: MarketContext, t: int, acct: Account) -> np.ndarray:
        from marlfin.rl.roles import compose_target

        d = self.model.dims
        if ctx.n_assets != d.n_assets or ctx.features.shape[2] != d.n_features:
            raise ValueError("checkpoint dimensions do not match the market panel")
        feat = ctx.features[t]
        if not np.isfinite(feat).all():
            return np.zeros(ctx.n_assets)
        port = np.concatenate([acct.w, [1.0 - acct.w.sum(), acct.drawdown, acct.last_turnover]])
        obs = np.concatenate([feat.ravel(), ctx.regime[t], port]).astype(np.float32)
        raw, _ = self.model._act(self.model.norm(obs), deterministic=True)
        return np.clip(compose_target(raw, acct.w, d.max_gross), 0.0, None)


def vol_target(w: np.ndarray, ctx: MarketContext, t: int, target: float = 0.10) -> np.ndarray:
    """Scale down (never up: no leverage) so estimated annual portfolio vol is at most `target`."""
    r = ctx.returns(t, VOL_WINDOW)
    if len(r) < 20 or w.sum() == 0:
        return w
    vol = float(np.sqrt(w @ np.cov(r, rowvar=False) @ w * ANN))
    return w * min(1.0, target / vol) if vol > 0 else w


def regime_filter(w: np.ndarray, ctx: MarketContext, t: int) -> np.ndarray:
    p_bear = float(ctx.regime[t][0])
    return w * (1.0 - p_bear)


STRATEGIES = {
    "equal_weight": equal_weight,
    "inverse_vol": inverse_vol,
    "hrp": hrp,
    "momentum_trend": momentum_trend,
}
