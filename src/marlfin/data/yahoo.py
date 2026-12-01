"""Yahoo public chart endpoint: daily adjusted OHLCV. Research use only; check Yahoo's terms."""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime, timezone

import pandas as pd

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
    )  # fmt: skip
    df = df.dropna()
    df = df[~df.index.duplicated(keep="last")]
    k = df["adjclose"] / df["close"]
    out = pd.DataFrame(
        {"open": df["open"] * k, "high": df["high"] * k, "low": df["low"] * k,
         "close": df["adjclose"], "volume": df["volume"]}
    )  # fmt: skip
    out.index.name = "date"
    return out
