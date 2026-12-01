"""Download daily adjusted OHLCV for a small multi-asset ETF universe from Yahoo's public chart endpoint.

Writes data/real/<SYMBOL>.csv (date, open, high, low, close, volume) where close is the
split/dividend-adjusted close so returns are total returns. High/low are rescaled by the
same adjustment factor. Research use only; check Yahoo's terms before redistributing data.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD"]
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"


def fetch(sym: str, start: str, end: str) -> pd.DataFrame:
    p1 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.fromisoformat(end).replace(tzinfo=timezone.utc).timestamp())
    req = urllib.request.Request(
        URL.format(sym=sym, p1=p1, p2=p2), headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - fixed https endpoint
        return parse_chart(json.load(r))


def parse_chart(payload: dict) -> pd.DataFrame:
    res = payload["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    df = pd.DataFrame(
        {"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
         "adjclose": adj, "volume": q["volume"]},
        index=idx,
    )
    df = df.dropna()
    df = df[~df.index.duplicated(keep="last")]
    k = df["adjclose"] / df["close"]
    out = pd.DataFrame(
        {"open": df["open"] * k, "high": df["high"] * k, "low": df["low"] * k,
         "close": df["adjclose"], "volume": df["volume"]}
    )
    out.index.name = "date"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--start", default="2005-01-03")
    ap.add_argument("--end", default=datetime.now(timezone.utc).date().isoformat())
    ap.add_argument("--symbols", nargs="*", default=UNIVERSE)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for s in a.symbols:
        df = fetch(s, a.start, a.end)
        df.to_csv(out / f"{s}.csv")
        print(f"{s}: {len(df)} rows {df.index[0].date()} -> {df.index[-1].date()}")


if __name__ == "__main__":
    main()
