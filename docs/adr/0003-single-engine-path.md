# ADR 0003: One engine path for backtest, replay and live

Status: accepted

## Context
v1 evaluated policies in a Gym environment and served a different, replay-only code path.

## Decision
`TradingEngine.step()` is the only code that turns data into orders. Backtests run the engine with a throw-away broker. Orders decided at close t fill at close t+1 with fees and slippage.

## Rationale
Avoids training-serving skew (Google Cloud MLOps guidance). The next-bar fill removes the same-bar lookahead that flatters close-to-close backtests.

## Consequences
Backtests are slower than vectorised ones but identical to what paper trading would do. The Gym environment remains only for MARL training.
