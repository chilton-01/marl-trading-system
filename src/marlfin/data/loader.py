"""Load real OHLCV from per-symbol CSVs (intraday or daily) into a MarketPanel.

Expected columns (case-insensitive): date/datetime/timestamp, open, high, low, close, volume.
No back-filling: assets are inner-joined on common dates and any NaN row is dropped.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from marlfin.data.panel import MarketPanel


def _read_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = next((c for c in ("date", "datetime", "timestamp", "time") if c in df.columns), None)
    if tcol is None:
        raise ValueError(f"{path.name}: no date/datetime/timestamp column")
    df[tcol] = pd.to_datetime(df[tcol], utc=False, errors="coerce")
    df = df.dropna(subset=[tcol]).set_index(tcol).sort_index()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    # Collapse intraday bars to daily OHLCV
    daily = df.groupby(df.index.normalize()).agg(
        {"high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return daily[~daily.index.duplicated(keep="last")]


def load_csv_panel(data_dir: str | Path, symbols: list[str] | None = None) -> MarketPanel:
    data_dir = Path(data_dir)
    files = {p.stem.upper(): p for p in sorted(data_dir.glob("*.csv"))}
    wanted = [s.upper() for s in symbols] if symbols else list(files)
    missing = [s for s in wanted if s not in files]
    if missing:
        raise FileNotFoundError(f"missing CSVs for {missing} in {data_dir}")
    frames = {s: _read_one(files[s]) for s in wanted}
    parts = {
        name: pd.concat({s: f[name] for s, f in frames.items()}, axis=1, join="inner")
        for name in ("close", "high", "low", "volume")
    }
    mask = pd.concat(parts.values(), axis=1).notna().all(axis=1)
    parts = {k: v.loc[mask] for k, v in parts.items()}
    return MarketPanel(parts["close"], parts["high"], parts["low"], parts["volume"])
