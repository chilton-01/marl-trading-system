# Architecture (v2)

Status: authoritative. Supersedes the "three role-split MARL agents + bolt-on LLM agents" design.
Scope: **paper trading and research only**. No real-money execution, no investment advice.

## 1. Why v1 was replaced

Evidence from the v1 walk-forward on six ETFs (SPY, QQQ, IWM, EFA, TLT, GLD, 17 folds, 3 seeds):

| Finding | Consequence |
| --- | --- |
| MARL Sharpe about 0.65 vs 0.707 for equal-weight buy-and-hold | The learned policy did not beat a free baseline. |
| A shuffled regime feature scored the same as the HMM regime | The regime input carried no usable information for the policy. |
| LLM agents had no defined job in the trading loop | Complexity without a measurable contribution. |
| No live data path, paper execution, runtime toggles or promotion gate | Not a system; a notebook pipeline with an API on top. |

Root causes: the architecture started from a technique (multi-agent RL) instead of a measurable
problem; nothing forced a component to prove value before it was wired in; research and serving
used different code paths.

## 2. Design principles and their sources

| Principle | Source | Applied as |
| --- | --- | --- |
| Use the simplest solution that works; prefer predefined workflows over autonomous agents; give agents ground truth, human checkpoints and stop conditions | Anthropic, "Building effective agents" | Core is deterministic code. The LLM is a bounded, schema-validated explainer with no order authority. |
| Feature toggles are inventory with a carrying cost; one decision point; static definitions with runtime override for ops toggles; each toggle has owner and expiry; expose state via an endpoint; test with flags in production, new, fallback-off and all-on configurations | Fowler and Hodgson, "Feature Toggles" | `trading/flags.py`, `flags.yaml`, `/v2/flags`, audit log, expiry check, flag-matrix tests. |
| A model is promoted only after it beats a baseline offline and is consistent across data segments; same pipeline code for experimentation and serving; monitoring and retrain triggers | Google Cloud, "MLOps: continuous delivery and automation pipelines" | One `TradingEngine.step()` path for backtest, replay and live. `/v2/compare` is the promotion gate. |
| Backtest overfitting is a false-positive problem; report the probability of a false discovery and compare with an equal-weight benchmark | Gort et al., arXiv 2209.05559; Bailey and Lopez de Prado (PSR/DSR) | Deflated Sharpe with the number of strategies tried, bootstrap CI, equal-weight benchmark in every comparison. |
| Layered environment, agent and application design; standard baselines; transaction cost and risk constraints | FinRL, arXiv 2011.09607 | Data, strategy, risk, broker and application layers; costs and slippage always on. |
| Mean-variance optimisation is unstable and 1/N is hard to beat out of sample; HRP avoids matrix inversion | DeMiguel, Garlappi and Uppal 2009; Lopez de Prado 2016 | Candidate strategies are 1/N, inverse-vol and HRP, not an expected-return optimiser. |
| The LLM must not hold excessive agency; validate outputs; treat retrieved text as untrusted | OWASP Top 10 for LLM Apps 2025 (LLM01, LLM05, LLM06, LLM09, LLM10) | LLM output is parsed against a schema, never executed, rate-limited, and proposals need a human decision. |
| Config in the environment; backing services as attached resources; stateless processes; logs as streams | 12-factor app | `MARLFIN_*` environment variables, SQL and Redis optional, state in stores. |

## 3. System overview

```mermaid
flowchart LR
  subgraph Data
    F[Feed: replay CSV / live Yahoo poll] --> P[MarketPanel + causal features]
  end
  subgraph Decision
    P --> S[Strategy registry]
    S --> O[Overlays: vol target, regime filter]
    O --> R[Risk engine: caps, turnover cap, drawdown breaker, kill switch]
  end
  R --> Q[Pending orders]
  Q -->|fill at next close, costs + slippage| B[Paper broker]
  B --> L[(Ledger, equity, audit)]
  FL[Feature decisions] -.selects.-> S
  FL -.gates.-> O
  FL -.gates.-> R
  L --> API[FastAPI + WebSocket]
  API --> UI[Dashboard /ui]
  API --> BR[Briefing: template or schema-validated LLM]
  BR -.read-only.-> L
```

Layers (dependencies point down only):

1. `marlfin.data`, `marlfin.regime`: market panel, causal features, causal HMM filter (reused from v1).
2. `marlfin.trading.strategies`: pure functions of the history up to day t. No I/O.
3. `marlfin.trading.risk`: pure functions from (target weights, account state, flags) to (final weights, reasons).
4. `marlfin.trading.broker`: paper broker with cash, positions, fees and slippage, and an append-only ledger. The `Broker` protocol is the seam for an external paper broker adapter.
5. `marlfin.trading.engine`: orchestrates one step; holds run state (running, paused, mode).
6. `marlfin.api`: authenticated HTTP and WebSocket, flags endpoint, dashboard.
7. `marlfin.agents`, `marlfin.rag`, `marlfin.llm`: read-only research assistant and briefing. Cannot place orders.

### Timing and leakage rules

* Decisions at the close of day t use data up to and including t.
* Orders decided at close t fill at close t+1. There is no same-bar fill.
* Features use trailing windows only; the HMM is fit on the first 70 percent of history and filtered causally.
* Replay reveals one bar per step; the live feed appends bars and never rewrites history.

### Backtest, replay and live are the same code

`TradingEngine.step()` is the only place a decision becomes an order. A backtest is the engine run
over a window with a throw-away broker. This prevents train/serve skew (Google MLOps) and means a
comparison result is exactly what the paper account would have done.

## 4. Feature flags

Defined in `src/marlfin/trading/flags.yaml`, evaluated only through `FeatureDecisions` (a single
decision layer, not scattered `if`). Each flag has a category, description, owner and (for
short-lived flags) an expiry; the API marks expired flags and a test fails on them.

| Flag | Category | Type | Default | Meaning |
| --- | --- | --- | --- | --- |
| `strategy.active` | experiment | choice | `equal_weight` | Which strategy drives the book. |
| `overlay.vol_target` | experiment | bool | off | Scale gross exposure to a target volatility. |
| `overlay.regime_filter` | experiment | bool | off | Scale exposure by (1 - P(bear)). Known to show no edge on the ETF set; kept as a controlled experiment. |
| `risk.drawdown_breaker` | ops | bool | on | Go to cash after a drawdown limit; cool-down then re-arm. |
| `risk.turnover_cap` | ops | bool | on | Limit one-step turnover. |
| `engine.kill_switch` | ops | bool | off | Cancel pending orders and place no new ones. |
| `feed.live` | release | bool | off | Poll Yahoo for new daily bars instead of replay. |
| `llm.briefing` | release | bool | off | Use the LLM to phrase the briefing (template used otherwise). |
| `llm.research_agent` | release | bool | off | Enable `/v1/research`. |
| `llm.require_human_approval` | permission | bool | on, locked | Proposals always need a human decision. Cannot be turned off through the API. |

Semantics: "off" always means the simple, safe behaviour. Ops flags may be changed at runtime by an
authenticated caller; every change is written to the audit log with the actor, old and new value.
Initial values can be overridden with `MARLFIN_FLAGS="overlay.vol_target=true,strategy.active=hrp"`.

## 5. Promotion gate

A strategy becomes the default only when `/v2/compare` (and the offline walk-forward) shows, over
the same window and costs:

1. Sharpe above the equal-weight benchmark with the bootstrap confidence interval of the difference
   not entirely below zero, and
2. Deflated Sharpe probability at or above 0.95 using the number of strategies tried, and
3. No single sub-period responsible for the whole result.

Otherwise it stays selectable but not default, and the dashboard labels it "unproven". The current
default and the evidence behind it are recorded in `docs/adr/0005-default-strategy.md`.

## 6. LLM and agent boundary

* The LLM receives a JSON snapshot (positions, equity, flags, last decisions) and returns a
  schema-validated briefing. It cannot call tools that trade; `propose_rebalance` only writes a
  pending proposal that a human approves.
* Retrieved documents are sanitised and treated as data, not instructions.
* Output is parsed, length-bounded and never evaluated. Token and step budgets bound cost.
* If the LLM is unavailable, a deterministic template briefing is returned. The system never
  depends on the LLM to trade.

## 7. Risk controls

Long-only, no leverage, per-asset cap, minimum trade size, turnover cap, drawdown breaker with
cool-down, kill switch, and a `flatten` admin action. These run after every strategy and overlay,
so no strategy (including MARL) can bypass them.

## 8. Operations

* Auth: constant-time API key check, fail-closed, per-key rate limit (Redis when configured).
* State: SQL stores for jobs and approvals; engine state is held in memory and a restart returns to the replay start; only flag values persist (`MARLFIN_FLAGS_STATE`). Durable ledger replay is future work.
* Observability: `/health`, `/v2/state`, WebSocket event stream, audit log.
* Config: environment variables only (12-factor). The compose file wires Postgres and Redis.

## 9. Non-goals and honest limits

* No claim of alpha. The default is the benchmark because nothing tested has proven better.
* Yahoo daily bars are delayed research data, not a tradable feed. Execution is simulated.
* The MARL checkpoint is trained on history; only dates after its validation window are out of sample.
* Docker, Postgres dialect and real Redis are not verified in this environment.

## 10. Roadmap

1. Run the walk-forward for the new strategies on a longer and wider universe.
2. External paper broker adapter (Alpaca paper API) behind the `Broker` protocol.
3. Scheduled retraining job and drift monitor that writes to the flag audit log.
4. Per-strategy capital allocation only after at least two strategies pass the promotion gate.
