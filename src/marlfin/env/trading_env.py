"""Portfolio environment with explicit, auditable accounting.

Timing: at the close of day t the agent observes features/regime (computed from data up to t),
chooses target weights, pays proportional cost on turnover, and holds them over t -> t+1
(earning the t -> t+1 return). Nothing from t+1 is visible when deciding.
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from marlfin.config import EnvConfig


@dataclass
class MarketData:
    features: np.ndarray  # (T, N, F), finite on the usable span
    fwd_returns: np.ndarray  # (T, N); row t = return from t to t+1 (last row NaN)
    regime: np.ndarray  # (T, K)
    dates: np.ndarray  # (T,)

    @property
    def n_assets(self) -> int:
        return self.features.shape[1]

    @property
    def n_features(self) -> int:
        return self.features.shape[2]

    @property
    def n_regimes(self) -> int:
        return self.regime.shape[1]

    @property
    def n_days(self) -> int:
        return self.features.shape[0]


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        data: MarketData,
        span: tuple[int, int],
        cfg: EnvConfig,
        random_start: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        lo, hi = span
        hi = min(hi, data.n_days - 1)  # last row has no forward return
        if hi - lo < 2:
            raise ValueError("span too short")
        self.data, self.cfg = data, cfg
        self.lo, self.hi = lo, hi
        self.random_start = random_start
        self.rng = np.random.default_rng(seed)
        self.rf_daily = (1 + cfg.risk_free_annual) ** (1 / 252) - 1
        self.cost_rate = cfg.cost_bps / 1e4

        n, f, k = data.n_assets, data.n_features, data.n_regimes
        self.n_assets = n
        self.layout = {
            "market": slice(0, n * f),
            "regime": slice(n * f, n * f + k),
            "portfolio": slice(n * f + k, n * f + k + n + 3),
        }
        obs_dim = n * f + k + n + 3
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(0.0, 1.0, (n,), np.float32)  # target weights

        self.t = self.start = self.end = lo
        self.w = np.zeros(n)
        self.nav = cfg.initial_nav
        self.peak = self.nav
        self.last_turnover = 0.0
        self.log: dict[str, list[float]] = {}

    # ------------------------------------------------------------------ helpers
    def _drawdown(self) -> float:
        return 1.0 - self.nav / self.peak

    def _obs(self) -> np.ndarray:
        d, t = self.data, self.t
        port = np.concatenate(
            [self.w, [1.0 - self.w.sum(), self._drawdown(), self.last_turnover]]
        )
        return np.concatenate([d.features[t].ravel(), d.regime[t], port]).astype(np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        span = self.hi - self.lo
        if self.random_start and span > self.cfg.episode_len:
            self.start = int(self.rng.integers(self.lo, self.hi - self.cfg.episode_len + 1))
            self.end = self.start + self.cfg.episode_len
        else:
            self.start, self.end = self.lo, self.hi
        if options and "start" in options:
            self.start = int(options["start"])
        self.t = self.start
        self.w = np.zeros(self.n_assets)
        self.nav = self.cfg.initial_nav
        self.peak = self.nav
        self.last_turnover = 0.0
        self.log = {k: [] for k in ("nav", "net_return", "turnover", "cost", "exposure")}
        return self._obs(), {}

    def step(self, action):
        target = np.clip(np.asarray(action, dtype=np.float64), 0.0, None)
        s = target.sum()
        if s > self.cfg.max_gross:
            target *= self.cfg.max_gross / s
        turnover = float(np.abs(target - self.w).sum())
        cost = turnover * self.cost_rate

        r = self.data.fwd_returns[self.t]
        cash_w = 1.0 - target.sum()
        gross_growth = 1.0 + float(target @ r) + cash_w * self.rf_daily
        net_growth = max(gross_growth - cost, 1e-6)

        dd_old = self._drawdown()
        self.nav *= net_growth
        self.peak = max(self.peak, self.nav)
        dd_new = self._drawdown()
        self.w = target * (1.0 + r) / max(gross_growth, 1e-6)
        self.last_turnover = turnover

        reward = self.cfg.reward_scale * (
            np.log(net_growth) - self.cfg.drawdown_coef * max(dd_new - dd_old, 0.0)
        )
        self.log["nav"].append(self.nav)
        self.log["net_return"].append(net_growth - 1.0)
        self.log["turnover"].append(turnover)
        self.log["cost"].append(cost)
        self.log["exposure"].append(float(target.sum()))

        self.t += 1
        truncated = self.t >= self.end
        obs = self._obs()
        info = {"nav": self.nav, "turnover": turnover, "exposure": float(target.sum())}
        return obs, float(reward), False, truncated, info
