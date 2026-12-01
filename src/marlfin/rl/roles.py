"""Role-split agents: what each agent observes and how their actions compose into weights.

  signal    -> cross-sectional preference (softmax over assets)      [sees asset features]
  risk      -> gross exposure in [0, max_gross] (cash is the rest)    [sees regime, drawdown, market aggregates]
  execution -> partial-rebalance rate in [0.02, 1] (cost control)     [sees current weights, turnover]

All three share one team reward (net log growth with drawdown penalty), so they must cooperate.
Raw (pre-squash) Gaussian actions are what the PPO ratio is computed on; the squashing
transforms are deterministic, so the policy-gradient ratio is unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

AGENTS = ("signal", "risk", "execution")
MIN_RATE = 0.02


@dataclass(frozen=True)
class Dims:
    obs_dim: int
    n_assets: int
    n_features: int
    n_regimes: int
    max_gross: float

    @property
    def market(self) -> slice:
        return slice(0, self.n_assets * self.n_features)

    @property
    def regime(self) -> slice:
        s = self.n_assets * self.n_features
        return slice(s, s + self.n_regimes)

    @property
    def portfolio(self) -> slice:
        s = self.n_assets * self.n_features + self.n_regimes
        return slice(s, s + self.n_assets + 3)

    @property
    def agent_obs_dims(self) -> dict[str, int]:
        n, f, k = self.n_assets, self.n_features, self.n_regimes
        return {"signal": n * f + k + n, "risk": k + 2 + f, "execution": k + n + 3 + f}

    @property
    def agent_act_dims(self) -> dict[str, int]:
        return {"signal": self.n_assets, "risk": 1, "execution": 1}


def agent_views(z: torch.Tensor, d: Dims) -> dict[str, torch.Tensor]:
    """Slice the (normalised) global observation into each agent's private view."""
    n, f = d.n_assets, d.n_features
    market = z[:, d.market]
    mean_feat = market.reshape(-1, n, f).mean(dim=1)
    reg, port = z[:, d.regime], z[:, d.portfolio]
    return {
        "signal": torch.cat([market, reg, port[:, :n]], dim=1),
        "risk": torch.cat([reg, port[:, n : n + 2], mean_feat], dim=1),
        "execution": torch.cat([reg, port, mean_feat], dim=1),
    }


def compose_target(raw: dict[str, np.ndarray], current_w: np.ndarray, max_gross: float) -> np.ndarray:
    """Turn the three agents' raw actions into the target weights sent to the env."""
    a = raw["signal"]
    e = np.exp(a - a.max())
    desired = e / e.sum()
    gross = max_gross / (1.0 + np.exp(-float(raw["risk"][0])))
    rate = MIN_RATE + (1 - MIN_RATE) / (1.0 + np.exp(-float(raw["execution"][0])))
    return current_w + rate * (gross * desired - current_w)
