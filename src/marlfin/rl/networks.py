"""Small MLPs for actors and the centralised critic, plus running observation normalisation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def _mlp(i: int, h: int, o: int, out_gain: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(i, h), nn.LayerNorm(h), nn.Tanh(),
                        nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))  # fmt: skip
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, np.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, out_gain)
    return net


class GaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.net = _mlp(obs_dim, hidden, act_dim, 0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def dist(self, x: torch.Tensor) -> Normal:
        return Normal(self.net(x), self.log_std.exp())


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int):
        super().__init__()
        self.net = _mlp(obs_dim, hidden, 1, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class RunningNorm:
    """Welford running mean/std; frozen during a rollout, updated between iterations."""

    def __init__(self, dim: int, clip: float = 10.0):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4
        self.clip = clip

    def update(self, x: np.ndarray) -> None:
        b_mean, b_var, b_n = x.mean(0), x.var(0), len(x)
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean = self.mean + delta * b_n / tot
        m2 = self.var * self.count + b_var * b_n + delta**2 * self.count * b_n / tot
        self.var = m2 / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip)

    def state(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load(self, s: dict) -> None:
        self.mean, self.var, self.count = s["mean"], s["var"], s["count"]
