"""Market data container, shared by synthetic and real loaders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MarketPanel:
    """Aligned daily OHLCV for several assets. All frames: index=DatetimeIndex, columns=symbols."""

    close: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    volume: pd.DataFrame

    def __post_init__(self) -> None:
        idx, cols = self.close.index, self.close.columns
        for name in ("high", "low", "volume"):
            f = getattr(self, name)
            if not (f.index.equals(idx) and f.columns.equals(cols)):
                raise ValueError(f"{name} is not aligned with close")
        if not idx.is_monotonic_increasing or idx.has_duplicates:
            raise ValueError("index must be strictly increasing")
        if (self.close <= 0).any().any() or self.close.isna().any().any():
            raise ValueError("close must be positive and NaN-free")

    @property
    def symbols(self) -> list[str]:
        return list(self.close.columns)

    @property
    def n_days(self) -> int:
        return len(self.close)

    def returns(self) -> pd.DataFrame:
        """Simple close-to-close returns; row t is the return from t-1 to t."""
        return self.close.pct_change()

    def jump_report(self, threshold: float = 0.25) -> pd.DataFrame:
        """Days with |return| above threshold: usually unadjusted splits/bad ticks."""
        r = self.returns().stack()
        return r[r.abs() > threshold].rename("return").reset_index(names=["date", "symbol"])


def synthetic_panel(
    n_assets: int = 5, n_days: int = 1800, seed: int = 0, start: str = "2015-01-01"
) -> tuple[MarketPanel, np.ndarray]:
    """Regime-switching market with a common factor.

    Returns the panel and the true regime path (0=bear, 1=sideways, 2=bull) so regime
    detection can be tested against ground truth.
    """
    rng = np.random.default_rng(seed)
    # (daily drift, daily vol) per regime; bear is high-vol and negative drift
    mu = np.array([-0.0010, 0.0002, 0.0009])
    sigma = np.array([0.020, 0.009, 0.011])
    stay = np.array([0.97, 0.96, 0.97])
    trans = np.zeros((3, 3))
    for k in range(3):
        trans[k] = (1 - stay[k]) / 2
        trans[k, k] = stay[k]

    regime = np.zeros(n_days, dtype=int)
    regime[0] = 2
    for t in range(1, n_days):
        regime[t] = rng.choice(3, p=trans[regime[t - 1]])

    market = rng.normal(mu[regime], sigma[regime])
    beta = rng.uniform(0.7, 1.3, n_assets)
    idio_vol = rng.uniform(0.006, 0.012, n_assets)
    alpha = rng.normal(0.0, 0.0002, n_assets)
    rets = market[:, None] * beta[None, :] + alpha + rng.normal(0, 1, (n_days, n_assets)) * idio_vol
    rets = np.clip(rets, -0.2, 0.2)

    dates = pd.bdate_range(start, periods=n_days)
    symbols = [f"ASSET{i}" for i in range(n_assets)]
    close = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=dates, columns=symbols)
    spread = np.abs(rng.normal(0, 0.004, (n_days, n_assets))) + 0.002
    high = close * (1 + spread)
    low = close * (1 - spread)
    vol_base = rng.uniform(5e5, 2e6, n_assets)
    volume = pd.DataFrame(
        vol_base * np.exp(rng.normal(0, 0.3, (n_days, n_assets)) + 0.5 * (regime == 0)[:, None]),
        index=dates,
        columns=symbols,
    )
    return MarketPanel(close, high, low, volume), regime
