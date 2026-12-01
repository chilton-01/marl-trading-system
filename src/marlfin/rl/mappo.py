"""MAPPO (centralised training, decentralised execution) for the role-split portfolio agents.

- Three actors with private observation views, one centralised critic on the global state.
- One team reward; one shared advantage estimate from the critic.
- GAE bootstraps through time-limit truncation using V(next_obs), so episode ends are not
  mistaken for terminal states.
- Observation normalisation is frozen within a rollout and used identically at evaluation.
- Rollouts use sampled actions; evaluation uses the deterministic mean.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from marlfin.config import PPOConfig
from marlfin.env.trading_env import PortfolioEnv
from marlfin.evaluation.baselines import Policy, rollout
from marlfin.evaluation.metrics import sharpe
from marlfin.rl.networks import Critic, GaussianActor, RunningNorm
from marlfin.rl.roles import AGENTS, Dims, agent_views, compose_target


def dims_from_env(env: PortfolioEnv) -> Dims:
    d = env.data
    return Dims(env.observation_space.shape[0], d.n_assets, d.n_features, d.n_regimes,
                env.cfg.max_gross)  # fmt: skip


class MAPPO:
    def __init__(self, dims: Dims, cfg: PPOConfig, seed: int = 0):
        torch.manual_seed(seed)
        self.dims, self.cfg = dims, cfg
        self.rng = np.random.default_rng(seed)
        self.actors = torch.nn.ModuleDict(
            {
                a: GaussianActor(dims.agent_obs_dims[a], dims.agent_act_dims[a], cfg.hidden)
                for a in AGENTS
            }
        )
        self.critic = Critic(dims.obs_dim, cfg.hidden)
        self.norm = RunningNorm(dims.obs_dim)
        params = list(self.actors.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(params, lr=cfg.lr, eps=1e-5)

    # ------------------------------------------------------------------ acting
    def _act(self, z: np.ndarray, deterministic: bool) -> tuple[dict, dict]:
        zt = torch.as_tensor(z, dtype=torch.float32).unsqueeze(0)
        views = agent_views(zt, self.dims)
        raw, logp = {}, {}
        with torch.no_grad():
            for a in AGENTS:
                dist = self.actors[a].dist(views[a])
                act = dist.mean if deterministic else dist.sample()
                raw[a] = act[0].numpy()
                logp[a] = float(dist.log_prob(act).sum())
        return raw, logp

    def policy(self) -> Policy:
        """Deterministic evaluation policy usable with `rollout`."""
        self.actors.eval()

        def pol(obs: np.ndarray, env: PortfolioEnv) -> np.ndarray:
            raw, _ = self._act(self.norm(obs), deterministic=True)
            return compose_target(raw, env.w, self.dims.max_gross)

        return pol

    # --------------------------------------------------------------- collection
    def collect(self, env: PortfolioEnv, steps: int) -> dict[str, np.ndarray]:
        buf: dict[str, list] = {k: [] for k in ("obs", "next_obs", "rew", "cut", "val")}
        buf.update({f"act_{a}": [] for a in AGENTS})
        buf.update({f"logp_{a}": [] for a in AGENTS})
        raw_obs = []
        obs, _ = env.reset(seed=int(self.rng.integers(1 << 31)))
        self.actors.train()
        for _ in range(steps):
            z = self.norm(obs)
            raw, logp = self._act(z, deterministic=False)
            with torch.no_grad():
                v = float(self.critic(torch.as_tensor(z, dtype=torch.float32).unsqueeze(0)))
            nxt, r, term, trunc, _ = env.step(compose_target(raw, env.w, self.dims.max_gross))
            raw_obs.append(obs)
            buf["obs"].append(z)
            buf["next_obs"].append(self.norm(nxt))
            buf["rew"].append(r)
            buf["val"].append(v)
            buf["cut"].append(float(term or trunc))
            for a in AGENTS:
                buf[f"act_{a}"].append(raw[a])
                buf[f"logp_{a}"].append(logp[a])
            obs = nxt
            if term or trunc:
                obs, _ = env.reset(seed=int(self.rng.integers(1 << 31)))
        out = {k: np.asarray(v, dtype=np.float32) for k, v in buf.items()}
        self.norm.update(np.asarray(raw_obs))  # applied from the next iteration on
        return out

    # ------------------------------------------------------------------- update
    def _gae(self, b: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            v_next = self.critic(torch.as_tensor(b["next_obs"])).numpy()
        n = len(b["rew"])
        delta = b["rew"] + self.cfg.gamma * v_next - b["val"]
        adv = np.zeros(n, dtype=np.float32)
        last = 0.0
        for t in reversed(range(n)):
            cont = 0.0 if (t == n - 1 or b["cut"][t] > 0) else 1.0
            last = delta[t] + self.cfg.gamma * self.cfg.gae_lambda * cont * last
            adv[t] = last
        return adv, adv + b["val"]

    def update(self, b: dict[str, np.ndarray]) -> dict[str, float]:
        c = self.cfg
        adv, ret = self._gae(b)
        obs = torch.as_tensor(b["obs"])
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)
        acts = {a: torch.as_tensor(b[f"act_{a}"]) for a in AGENTS}
        old_lp = {a: torch.as_tensor(b[f"logp_{a}"]) for a in AGENTS}
        n = len(obs)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        k = 0
        for _ in range(c.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, c.minibatch):
                idx = perm[i : i + c.minibatch]
                ad = adv_t[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                views = agent_views(obs[idx], self.dims)
                pol_loss, ent = 0.0, 0.0
                for a in AGENTS:
                    dist = self.actors[a].dist(views[a])
                    lp = dist.log_prob(acts[a][idx]).sum(-1)
                    ratio = (lp - old_lp[a][idx]).exp()
                    s1 = ratio * ad
                    s2 = ratio.clamp(1 - c.clip, 1 + c.clip) * ad
                    pol_loss = pol_loss - torch.min(s1, s2).mean()
                    ent = ent + dist.entropy().sum(-1).mean()
                v_loss = (self.critic(obs[idx]) - ret_t[idx]).pow(2).mean()
                loss = pol_loss + c.value_coef * v_loss - c.entropy_coef * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.actors.parameters()) + list(self.critic.parameters()), c.max_grad_norm
                )
                self.opt.step()
                stats["policy_loss"] += float(pol_loss.detach())
                stats["value_loss"] += float(v_loss.detach())
                stats["entropy"] += float(ent.detach())
                k += 1
        return {key: v / max(k, 1) for key, v in stats.items()}

    # ----------------------------------------------------------------- training
    def train(
        self,
        train_env: PortfolioEnv,
        val_env: PortfolioEnv,
        rf_daily: float = 0.0,
        log: Callable[[dict], None] | None = None,
    ) -> list[dict]:
        """Train; restore the checkpoint with the best *validation* Sharpe (never test)."""
        c = self.cfg

        def val_score() -> float:
            return sharpe(rollout(val_env, self.policy()).returns, rf_daily)

        best_score, best_state = val_score(), self.state_dict()
        history: list[dict] = []
        for it in range(1, c.iterations + 1):
            stats = self.update(self.collect(train_env, c.rollout_steps))
            stats["iter"] = it
            if it % c.eval_every == 0 or it == c.iterations:
                stats["val_sharpe"] = val_score()
                if stats["val_sharpe"] > best_score:
                    best_score, best_state = stats["val_sharpe"], self.state_dict()
            history.append(stats)
            if log:
                log(stats)
        self.load_state_dict(best_state)
        return history

    # -------------------------------------------------------------- persistence
    def state_dict(self) -> dict:
        return {
            "actors": copy.deepcopy(self.actors.state_dict()),
            "critic": copy.deepcopy(self.critic.state_dict()),
            "norm": copy.deepcopy(self.norm.state()),
        }

    def load_state_dict(self, s: dict) -> None:
        self.actors.load_state_dict(s["actors"])
        self.critic.load_state_dict(s["critic"])
        self.norm.load(s["norm"])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.state_dict(), "dims": self.dims.__dict__}, path)

    @classmethod
    def load(cls, path: str | Path, cfg: PPOConfig) -> MAPPO:
        blob = torch.load(path, weights_only=False)
        m = cls(Dims(**blob["dims"]), cfg)
        m.load_state_dict(blob["state"])
        return m
