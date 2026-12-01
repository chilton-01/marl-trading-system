"""Market data sources. Replay is the panel itself (the engine reveals one bar per step);
`YahooLiveFeed` appends newly published daily bars and never rewrites history."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from marlfin.data.loader import load_csv_panel
from marlfin.data.panel import MarketPanel, synthetic_panel

Fetcher = Callable[[str, str, str], pd.DataFrame]


def load_panel(data_dir: str | None) -> tuple[MarketPanel, str]:
    """Real CSVs if present, otherwise a synthetic market. Returns (panel, source label)."""
    if data_dir and Path(data_dir).is_dir() and any(Path(data_dir).glob("*.csv")):
        return load_csv_panel(data_dir), f"csv:{data_dir}"
    return synthetic_panel(6, 1500, 0)[0], "synthetic"


class YahooLiveFeed:
    def __init__(self, fetcher: Fetcher | None = None, lookback_days: int = 10):
        if fetcher is None:
            from marlfin.data.yahoo import fetch as fetcher
        self.fetch = fetcher
        self.lookback = lookback_days

    def extend(self, panel: MarketPanel, today: date | None = None) -> MarketPanel | None:
        today = today or date.today()
        last = panel.close.index[-1]
        start = (last - timedelta(days=self.lookback)).date().isoformat()
        end = (today + timedelta(days=1)).isoformat()
        frames = {s: self.fetch(s, start, end) for s in panel.symbols}
        common = None
        for f in frames.values():
            common = f.index if common is None else common.intersection(f.index)
        new_idx = [d for d in (common if common is not None else []) if d > last]
        if not new_idx:
            return None
        parts = {}
        for name in ("close", "high", "low", "volume"):
            cols = {}
            for s, f in frames.items():
                series = f[name]
                if name != "volume" and last in f.index:
                    series = series * (panel.close.at[last, s] / f.at[last, "close"])
                cols[s] = series.loc[new_idx]
            parts[name] = pd.concat([getattr(panel, name), pd.DataFrame(cols)])
        return MarketPanel(parts["close"], parts["high"], parts["low"], parts["volume"])
