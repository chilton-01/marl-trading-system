"""Paper broker: cash, fractional positions, fees and slippage, append-only ledger.

`Broker` is the seam for a real or external paper broker; the engine only uses these methods.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Broker(Protocol):
    def equity(self, prices: np.ndarray) -> float: ...
    def weights(self, prices: np.ndarray) -> np.ndarray: ...
    def rebalance(self, prices: np.ndarray, target_w: np.ndarray, ts: str) -> list[dict]: ...


class PaperBroker:
    def __init__(self, symbols: list[str], cash: float = 100_000.0,
                 cost_bps: float = 5.0, slippage_bps: float = 5.0):  # fmt: skip
        self.symbols = list(symbols)
        self.initial_cash = cash
        self.cost = cost_bps / 1e4
        self.slip = slippage_bps / 1e4
        self.reset()

    def reset(self) -> None:
        self.cash = self.initial_cash
        self.shares = np.zeros(len(self.symbols))
        self.ledger: list[dict] = []
        self.total_fees = 0.0

    def equity(self, prices: np.ndarray) -> float:
        return float(self.cash + self.shares @ prices)

    def weights(self, prices: np.ndarray) -> np.ndarray:
        e = self.equity(prices)
        return self.shares * prices / e if e > 0 else np.zeros_like(self.shares)

    def positions(self, prices: np.ndarray) -> list[dict]:
        e = self.equity(prices)
        return [
            {"symbol": s, "shares": float(q), "price": float(p), "value": float(q * p),
             "weight": float(q * p / e) if e > 0 else 0.0}
            for s, q, p in zip(self.symbols, self.shares, prices, strict=True)
        ]  # fmt: skip

    def rebalance(self, prices: np.ndarray, target_w: np.ndarray, ts: str) -> list[dict]:
        fills: list[dict] = []
        e = self.equity(prices)
        delta = (target_w * e - self.shares * prices) / prices  # shares to trade
        for i in np.argsort(delta):  # sells first so buys are funded
            q = float(delta[i])
            if abs(q * prices[i]) < 1e-6:
                continue
            if q < 0:
                q = max(q, -float(self.shares[i]))
                px = prices[i] * (1 - self.slip)
                notional = -q * px
                fee = notional * self.cost
                self.cash += notional - fee
            else:
                px = prices[i] * (1 + self.slip)
                unit = px * (1 + self.cost)
                q = min(q, max(self.cash, 0.0) / unit)
                if q <= 0:
                    continue
                notional = q * px
                fee = notional * self.cost
                self.cash -= notional + fee
            self.shares[i] += q
            self.total_fees += fee
            fills.append({"ts": ts, "symbol": self.symbols[i], "side": "buy" if q > 0 else "sell",
                          "qty": abs(q), "price": float(px), "fee": float(fee)})  # fmt: skip
        self.ledger.extend(fills)
        return fills
