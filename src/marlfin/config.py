"""Typed configuration. All tunables live here; nothing is hard-coded in modules."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    n_assets: int = 5
    n_days: int = 1800
    seed: int = 0
    data_dir: str | None = None  # if set, load CSVs from here instead of synthetic data
    symbols: list[str] = Field(default_factory=list)


class SplitConfig(BaseModel):
    train_days: int = 756
    val_days: int = 126
    test_days: int = 126
    step_days: int = 126
    embargo_days: int = 5  # gap between spans so rolling-feature windows cannot straddle them


class EnvConfig(BaseModel):
    cost_bps: float = 10.0  # one-way proportional cost per unit turnover
    risk_free_annual: float = 0.05
    max_gross: float = 1.0  # no leverage
    episode_len: int = 126
    reward_scale: float = 100.0
    drawdown_coef: float = 2.0
    initial_nav: float = 1_000_000.0


class PPOConfig(BaseModel):
    hidden: int = 64
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 6
    minibatch: int = 256
    rollout_steps: int = 1024
    iterations: int = 40
    entropy_coef: float = 0.005
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    eval_every: int = 5


class RunConfig(BaseModel):
    data: DataConfig = DataConfig()
    split: SplitConfig = SplitConfig()
    env: EnvConfig = EnvConfig()
    ppo: PPOConfig = PPOConfig()
    n_regimes: int = 3
    regime_mode: str = "hmm"  # "hmm" | "none" | "shuffled" (ablation controls)
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2])

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f) or {})


class ServiceSettings(BaseModel):
    """Runtime settings for the API/LLM layer, read from environment variables."""

    api_keys: list[str] = Field(default_factory=list)
    rate_limit_per_min: int = 60
    llm_base_url: str = "http://localhost:8001/v1"
    llm_api_key: str = ""
    llm_model: str = "local-model"
    database_url: str = ""  # empty -> in-memory stores (not durable)
    redis_url: str = ""  # empty -> in-process rate limiter (single replica only)
    flags: str = ""  # startup flag overrides, e.g. "strategy.active=hrp,overlay.vol_target=true"
    flags_state_path: str = ""  # empty -> runtime flag changes are not persisted
    data_dir: str = "data/real"  # CSV directory; synthetic market if missing
    marl_checkpoint: str = ""  # optional MAPPO checkpoint; enables the experimental marl_mappo strategy
    replay_days: int = 250

    @classmethod
    def from_env(cls) -> ServiceSettings:
        keys = [k.strip() for k in os.getenv("MARLFIN_API_KEYS", "").split(",") if k.strip()]
        return cls(
            api_keys=keys,
            rate_limit_per_min=int(os.getenv("MARLFIN_RATE_LIMIT_PER_MIN", "60")),
            llm_base_url=os.getenv("MARLFIN_LLM_BASE_URL", "http://localhost:8001/v1"),
            llm_api_key=os.getenv("MARLFIN_LLM_API_KEY", ""),
            llm_model=os.getenv("MARLFIN_LLM_MODEL", "local-model"),
            database_url=os.getenv("MARLFIN_DATABASE_URL", ""),
            redis_url=os.getenv("MARLFIN_REDIS_URL", ""),
            flags=os.getenv("MARLFIN_FLAGS", ""),
            flags_state_path=os.getenv("MARLFIN_FLAGS_STATE", ""),
            data_dir=os.getenv("MARLFIN_DATA_DIR", "data/real"),
            marl_checkpoint=os.getenv("MARLFIN_MARL_CHECKPOINT", ""),
            replay_days=int(os.getenv("MARLFIN_REPLAY_DAYS", "250")),
        )
