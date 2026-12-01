# ADR 0005: Default strategy is equal weight

Status: accepted. Revisit when `/v2/compare` shows a strategy that passes the promotion gate.

## Context

The v1 rebuild found no edge for the MARL policy on real ETFs (see README). The v2 design requires every strategy to prove
value against buy-and-hold equal weight before it can become the default. The gate (`marlfin.trading.compare`):

- the 95% stationary-bootstrap CI of the active-return Sharpe (strategy minus benchmark) has a lower bound above 0, and
- the Deflated Sharpe Ratio (deflated by the 5 strategies tried) is above 0.95.

## Evidence

Data: `data/real`, 6 ETFs (EFA, GLD, IWM, QQQ, SPY, TLT), daily adjusted closes to 2026-11-30. Costs: 5 bps fee + 5 bps slippage per side,
fills at the next close. The MARL checkpoint is `runs/real_hmm/fold16_seed0.pt`; its out-of-sample period starts 2017-01-11, so every window below is out of sample for it.
Reproduce with `GET /v2/compare?days=N&overrides=...`.

1500 trading days (2020-12-08 to 2026-11-30), default flags (drawdown breaker and turnover cap on):

| Strategy | Sharpe | CAGR | Max DD | Active IR CI | DSR | Proven |
|---|---|---|---|---|---|---|
| Benchmark (buy-hold EW) | 0.674 | 9.1% | 26.8% | | | |
| equal_weight | 0.593 | 7.2% | 28.1% | [-0.96, 0.15] | 0.90 | no |
| inverse_vol | 0.687 | 8.0% | 25.8% | [-0.97, 0.28] | 0.93 | no |
| hrp | 0.548 | 5.5% | 24.2% | [-1.24, 0.13] | 0.88 | no |
| momentum_trend | 0.664 | 5.4% | 14.7% | [-1.17, 0.29] | 0.92 | no |
| marl_mappo | 0.665 | 4.5% | 14.3% | [-1.43, 0.11] | 0.93 | no |

Other runs on the same window and the last 252 days gave the same conclusion: no strategy has a CI above zero.
With the breaker and turnover cap off, equal weight is Sharpe 0.685 and CAGR 8.8% (benchmark 0.674 and 9.1%), so the controls cost about 1.6 points of CAGR here.
The volatility-target overlay lowered return and drawdown together and improved no Sharpe.

### Full-history study (2005-06 to 2026-11, 5,392 days; `scripts/research_walkforward.py`)

The 1,500-day window above is short. A second study used all history, nine candidates with literature-default parameters
(inverse-vol and HRP, daily or monthly; 200-day trend and 12-1 momentum filters, monthly), risk controls off, same costs and fills.
The benchmark is entered on the same bar as the book (earlier the book lagged it by one bar, a bug fixed in this change).
Halves: 2005-2015 (H1) and 2016-2026 (H2). Sharpe difference is the paired bootstrap 95% CI of Sharpe(strategy) - Sharpe(benchmark).

| | Sharpe (full) | CAGR | Max DD | Sharpe diff CI (full) | Sharpe diff CI (H2) |
|---|---|---|---|---|---|
| Benchmark | 0.76 | 10.3% | 34.9% | | |
| inverse_vol (monthly) | 0.85 | 9.8% | 28.2% | [-0.03, +0.19] | [-0.14, +0.17] |
| hrp (monthly) | 0.86 | 7.9% | 24.1% | [-0.13, +0.34] | [-0.37, +0.26] |
| trend_invvol (monthly) | 0.81 | 6.9% | 15.9% | [-0.21, +0.35] | [-0.48, +0.25] |
| top3_trend (monthly) | 0.78 | 4.7% | 12.3% | [-0.29, +0.36] | [-0.54, +0.23] |

- No candidate has a Sharpe-difference CI above zero in the full sample or in H2. Several look better in H1 (Sharpe +0.2 to +0.3, drawdown 8-15%), and that does not persist.
- Picking the best H1 candidate and testing it untouched on H2 gave no outperformance: hrp (monthly) Sharpe 0.82 vs 0.87, CAGR 8.1% vs 12.7%.
- Total return was below buy-and-hold for every candidate in the full sample (long-only, no leverage, cash earns 0 in the simulator).
  With an assumed 2% cash yield (not in the data) the picture is the same; the H1-selected candidate reached Sharpe 0.90 vs 0.87 in H2, CI [-0.36, +0.43], with CAGR 5.3% vs 12.7%.
- The honest reading: de-risking strategies cut drawdown by roughly a third to two thirds and cost return. That is a risk preference, not outperformance.

## Decision

- Default strategy: `equal_weight`. Nothing beat the benchmark, so the simplest strategy with the lowest cost wins by default.
- The risk controls stay on by default. They cost return in this window, and that cost is stated rather than hidden.
- `marl_mappo` stays available behind the flag, labelled experimental. It reduces drawdown (14% vs 27%) at lower return; that is a different risk profile, not an edge.
- Overlays stay off.

## Consequences

- The system makes no performance claim. It is a paper-trading platform with controls, auditability and an evidence gate.
- The gate is deliberately strict; with about six years of data it can only detect large effects. Absence of proof is not proof of absence, but it is not a reason to ship the more complex option.
- 5 strategies were compared in several windows. The DSR accounts for 5 trials, not for the extra windows and flag sets, so a pass would still need out-of-time confirmation.
