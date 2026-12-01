import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "fetch_yahoo", Path(__file__).resolve().parents[1] / "scripts" / "fetch_yahoo.py"
)
fy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fy)

DAY = 86400


def _payload(ts, close, adj, **extra):
    n = len(ts)
    quote = {
        "open": [c for c in close],
        "high": [c and c * 1.01 for c in close],
        "low": [c and c * 0.99 for c in close],
        "close": close,
        "volume": [100] * n,
    }
    quote.update(extra)
    return {"chart": {"result": [{
        "timestamp": ts,
        "indicators": {"quote": [quote], "adjclose": [{"adjclose": adj}]},
    }]}}


def test_close_is_adjusted_and_ohlc_rescaled():
    p = _payload([0, DAY], [100.0, 100.0], [50.0, 100.0])
    df = fy.parse_chart(p)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df["close"].tolist() == [50.0, 100.0]
    assert np.isclose(df["open"].iloc[0], 50.0)
    assert np.isclose(df["high"].iloc[0], 50.5)
    assert df.index.name == "date"


def test_null_rows_dropped_and_duplicate_dates_keep_last():
    ts = [0, DAY, DAY + 10, 2 * DAY]
    close = [10.0, None, 12.0, 13.0]
    adj = [10.0, None, 12.0, 13.0]
    p = _payload(ts, close, adj)
    p["chart"]["result"][0]["indicators"]["quote"][0]["open"][1] = None
    df = fy.parse_chart(p)
    assert len(df) == 3
    assert df["close"].tolist() == [10.0, 12.0, 13.0]
    assert df.index.is_unique
