"""Policy rollout and passive baselines, all run through the same env (same costs, same timing)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from marlfin.env.trading_env import PortfolioEnv

Policy = Callable[[np.ndarray, PortfolioEnv], np.ndarray]


@dataclass
class EpisodeResult:
    returns: np.ndarray
    turnover: np.ndarray
    exposure: np.ndarray
    cost: np.ndarray

    @property
    def nav(self) -> np.ndarray:
        return np.cumprod(1 + self.returns)


def rollout(env: PortfolioEnv, policy: Policy, seed: int = 0) -> EpisodeResult:
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        obs, _, term, trunc, _ = env.step(policy(obs, env))
        done = term or trunc
    lg = env.log
    return EpisodeResult(
        np.array(lg["net_return"]), np.array(lg["turnover"]),
        np.array(lg["exposure"]), np.array(lg["cost"]),
    )  # fmt: skip


def cash_policy(obs, env):
    return np.zeros(env.n_assets)


def equal_weight_rebalanced(obs, env):
    return np.full(env.n_assets, env.cfg.max_gross / env.n_assets)


def equal_weight_buy_hold(obs, env):
    """Invest equally on day one, then never trade (weights drift)."""
    if env.t == env.start:
        return np.full(env.n_assets, env.cfg.max_gross / env.n_assets)
    return env.w.copy()


def make_random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)

    def policy(obs, env):
        return rng.dirichlet(np.ones(env.n_assets + 1))[: env.n_assets]

    return policy


def vol_match(returns: np.ndarray, reference: np.ndarray, rf_daily: float) -> np.ndarray:
    """Scale a baseline's excess returns to the reference's realised vol (ex-post benchmark).

    Separates "better risk-adjusted" from "just took less risk".
    """
    ex = returns - rf_daily
    sd = ex.std(ddof=1)
    k = reference.std(ddof=1) / sd if sd > 0 else 0.0
    return rf_daily + k * ex


BASELINES: dict[str, Policy] = {
    "cash": cash_policy,
    "equal_weight_rebalanced": equal_weight_rebalanced,
    "equal_weight_buy_hold": equal_weight_buy_hold,
}
