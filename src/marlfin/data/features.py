"""Causal feature engineering.

Every feature at row t uses data up to and including day t only. Normalisation uses a trailing
rolling z-score (never a whole-sample scaler) and nothing is back-filled, so features cannot
leak the future. Rows with insufficient history are NaN and dropped by `usable_start`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from marlfin.data.panel import MarketPanel

FEATURE_NAMES = [
    "ret_1", "ret_5", "ret_20", "vol_20", "rsi_14",
    "macd_hist", "bb_z", "atr_14", "vol_ratio", "mom_60",
]  # fmt: skip
Z_WINDOW = 252
Z_MIN = 60
CLIP = 5.0


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn  # dn==0 -> inf -> RSI 100; 0/0 -> NaN -> neutral 50
    return (100 - 100 / (1 + rs)).fillna(50.0).where(up.notna())


def _asset_features(c: pd.Series, h: pd.Series, lo: pd.Series, v: pd.Series) -> pd.DataFrame:
    r1 = c.pct_change()
    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    macd_hist = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / c
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    prev = c.shift(1)
    tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    f = pd.DataFrame(
        {
            "ret_1": r1,
            "ret_5": c.pct_change(5),
            "ret_20": c.pct_change(20),
            "vol_20": r1.rolling(20).std(),
            "rsi_14": (_rsi(c) - 50) / 25,
            "macd_hist": macd_hist,
            "bb_z": (c - sma20) / (2 * sd20.replace(0, np.nan)),
            "atr_14": tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c,
            "vol_ratio": np.log(v / v.rolling(20).mean()),
            "mom_60": c.pct_change(60),
        }
    )
    return f[FEATURE_NAMES]


def _rolling_z(f: pd.DataFrame) -> pd.DataFrame:
    mu = f.rolling(Z_WINDOW, min_periods=Z_MIN).mean()
    sd = f.rolling(Z_WINDOW, min_periods=Z_MIN).std().replace(0, np.nan)
    return ((f - mu) / sd).clip(-CLIP, CLIP)


def build_features(panel: MarketPanel) -> np.ndarray:
    """Return array (T, n_assets, n_features); NaN where history is insufficient."""
    per_asset = []
    for s in panel.symbols:
        f = _asset_features(panel.close[s], panel.high[s], panel.low[s], panel.volume[s])
        per_asset.append(_rolling_z(f).to_numpy())
    return np.stack(per_asset, axis=1)


def usable_start(features: np.ndarray) -> int:
    """First row index where every asset/feature is finite (and stays finite)."""
    ok = np.isfinite(features).all(axis=(1, 2))
    if not ok.any():
        raise ValueError("no usable feature rows; need more history")
    first = int(np.argmax(ok))
    if not ok[first:].all():
        raise ValueError("non-finite features after warm-up; check input data")
    return first
