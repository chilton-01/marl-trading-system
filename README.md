# marlfin: regime-aware multi-agent portfolio research platform

A rebuild of the legacy notebook project (`../marl-trading-system`) as an installable, tested Python
package with an honest evaluation protocol, an LLM/RAG research assistant and a secured API.

> Research software. Not investment advice. Paper trading only: no real orders are ever sent. Test data in
> this repo is **synthetic**; results on it say nothing about real-market edge.

## Quick start (one command)

Needs only Python 3.10+ and internet for the first install. No manual venv, keys or data steps.

```bash
git clone <repo-url> && cd marl-trading-platform
python run.py          # Windows: run.cmd or py run.py; macOS/Linux: ./run.sh or python3 run.py
```

First run creates `.venv`, installs dependencies (PyTorch is the slow part), generates an API key in
`.marlfin/api_key`, starts the server and opens the dashboard already signed in. Later runs start in seconds.
The repo bundles the 2005-2026 ETF CSVs (`data/real`, Yahoo adjusted close; check Yahoo's terms before
redistributing) and a default MARL checkpoint (`models/marl_default.pt`), so it works offline after install.

| Command | Effect |
|---|---|
| `python run.py --smoke` | start, exercise health/state/step/flags/compare/UI/auth, stop; exit code 0 = healthy |
| `python run.py --test` | install dev tools and run the test suite |
| `python run.py --refresh-data` | re-download prices up to today |
| `python run.py --port 9000 --no-browser` | choose port, do not open a browser |
| `python run.py --host 0.0.0.0` | listen on the network (default is localhost only; guard the key) |
| `python run.py --docker` | docker compose stack (api + postgres + redis); untested in this repo |

Settings can be placed in a local `.env` (see `.env.example`); real environment variables win. The launcher
never writes the key into tracked files.

## v2: paper-trading platform with runtime feature flags

The original design (MARL agents as the product) did not show an edge, so v2 puts a deterministic,
tested trading core in the middle and treats ML as an optional, flag-gated strategy that must earn its
place. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the decisions in [docs/adr/](docs/adr/).

**No strategy here has been shown to beat buy-and-hold equal weight** (see
[ADR 0005](docs/adr/0005-default-strategy.md)). The platform's value is the controls, auditability and
the evidence gate, not alpha.

```
data -> strategies -> overlays -> risk engine -> pending orders -> paper broker -> ledger
                                                  (one TradingEngine.step for backtest, replay and live)
FastAPI + WebSocket + dashboard (/ui) on top; read-only LLM briefing beside it
```

Quickstart (Windows PowerShell; use `export` elsewhere):

```powershell
$env:MARLFIN_API_KEYS="dev-key"
$env:MARLFIN_FLAGS_STATE="runs/flags_state.json"           # optional: persist flag changes
$env:MARLFIN_MARL_CHECKPOINT="runs/real_hmm/fold16_seed0.pt" # optional: enables marl_mappo
uvicorn marlfin.api.main:app --app-dir src --port 8000
# open http://localhost:8000/ui and paste the API key
```

Flags (changed live from the dashboard or `PUT /v2/flags/{name}`, every change is audited):

| Flag | Kind | Default | Effect |
|---|---|---|---|
| `strategy.active` | experiment | `equal_weight` | `equal_weight`, `inverse_vol`, `hrp`, `momentum_trend`, `marl_mappo` |
| `overlay.vol_target` | experiment | off | scale exposure to a volatility target |
| `overlay.regime_filter` | experiment | off | cut exposure in high-risk regimes |
| `risk.drawdown_breaker` | ops | on | de-risk after a drawdown limit |
| `risk.turnover_cap` | ops | on | limit daily turnover |
| `engine.kill_switch` | ops | off | stop new trades immediately |
| `feed.live` | release | off | poll Yahoo for new bars instead of replaying history |
| `llm.briefing` | release | off | LLM-written briefing (a templated one is always available) |
| `llm.research_agent` | release | off | enables `/v1/research` |
| `llm.require_human_approval` | permission | on, **locked** | cannot be changed at runtime |

Engine endpoints: `GET /v2/state|curve|orders|events|flags|flags/audit|briefing`, `GET /v2/compare`,
`POST /v2/engine/step|run|pause|reset|flatten|poll`, `WS /ws/stream`, `GET /ui`. Engine state is in
memory: a restart returns to the replay start; only flags persist (via `MARLFIN_FLAGS_STATE`).
The Docker image bundles `data/real` and `models/marl_default.pt`; set `MARLFIN_DATA_DIR` to use other CSVs. Startup flag overrides: `MARLFIN_FLAGS="strategy.active=hrp,overlay.vol_target=true"`.

`/v2/compare` runs every strategy through the same engine and costs (5 bps fee + 5 bps slippage) and reports two gates.
`proven_better` (beats on return) needs the bootstrap CI lower bound of the active-return Sharpe above 0;
`proven_risk_adjusted` needs the paired Sharpe-difference CI lower bound above 0. Both also need a Deflated Sharpe above 0.95.
`scripts/research_walkforward.py` reproduces the 2005-2026 candidate study (ADR 0005): nothing passes either gate;
trend and risk-parity candidates roughly halve drawdown but give up return, and their Sharpe edge does not survive the 2016-2026 half.

The sections below describe the v1 research code, which the v2 engine reuses (features, HMM, MAPPO).

## What was wrong with the notebooks (and what replaces it)

| Legacy problem | Fix here |
|---|---|
| HMM regimes from a *smoothed* fit over the full sample (look-ahead leak) | HMM fit on the train span only; regime probabilities are **forward-filtered** (`regime/hmm.py`) |
| `bfill` / full-sample normalisation leaking the future into features | Trailing rolling z-scores, no back-fill (`data/features.py`) |
| Same-day signal and return (decide and earn on the same bar) | Decide at close *t*, hold *t→t+1*, pay cost on turnover (`env/trading_env.py`) |
| No baselines, single seed, one split | Cash, equal-weight (rebalanced / buy-hold), random-policy null, vol-matched benchmark; walk-forward folds with embargo; multi-seed (`evaluation/`) |
| Headline Sharpe with no uncertainty | Stationary-bootstrap CI, Probabilistic and Deflated Sharpe (`evaluation/metrics.py`) |
| "Multi-agent" without a coordination story | Role-split MAPPO (CTDE): signal / risk / execution agents share a team reward (`rl/`) |
| Regime features never tested | Ablation modes `hmm` / `none` / `shuffled` via `--regime-mode` |

## Layout

```
src/marlfin/
  data/        panel, CSV loader, causal features, walk-forward splits
  regime/      Gaussian HMM with forward filtering
  env/         Gymnasium PortfolioEnv (costs, risk-free cash, drawdown-aware reward)
  rl/          MAPPO: role heads, centralised critic, GAE, validation-based checkpointing
  evaluation/  metrics, baselines, walk-forward runner (CLI)
  rag/         chunking, BM25 + dense retrieval fused by RRF, golden-set evaluation
  llm/         provider-agnostic client (OpenAI-compatible: OpenAI/Azure/vLLM/SGLang/Ollama) + FakeLLM
  agents/      typed tools, guardrails, bounded research agent, human approval queue
  api/         FastAPI app: API-key auth, rate limiting, job polling, WebSocket replay
  storage/     SQLAlchemy job/approval stores (SQLite or PostgreSQL), Redis shared rate limiter
  trading/     v2: flags, strategies, risk, paper broker, feed, engine, compare, briefing
tests/         84 tests (core, services, storage, trading engine and API), fully offline
```

## Run it

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # pulls torch; pick a CUDA/CPU wheel index first if needed
pytest -q ; ruff check src tests

marlfin-walkforward --out runs/latest                  # synthetic data by default
marlfin-walkforward --regime-mode shuffled             # ablation control

$env:MARLFIN_API_KEYS="dev-key"                        # comma-separated; empty = all requests rejected
$env:MARLFIN_LLM_BASE_URL="http://localhost:8001/v1"   # e.g. a vLLM server
$env:MARLFIN_LLM_API_KEY="..."
uvicorn marlfin.api.main:app --port 8000
curl -H "X-API-Key: dev-key" http://localhost:8000/v1/regime
```

Docker: set `POSTGRES_PASSWORD` in `.env`, then `docker compose up --build` (api + postgres + redis, with
healthchecks). Without `MARLFIN_DATABASE_URL` / `MARLFIN_REDIS_URL` the API falls back to in-memory
stores (state lost on restart, limiter per process). The SQL layer is tested on SQLite and the Redis limiter
on fakeredis; **the compose stack and the PostgreSQL dialect have not been run in this repo's CI yet**.
Tables are created at startup (`create_all`); use Alembic migrations before multi-replica production use.
CI (`.github/workflows/ci.yml`) runs ruff and pytest.

Real data: `python scripts/fetch_yahoo.py` writes `data/real/*.csv` (Yahoo adjusted close), then
`marlfin-walkforward --config configs/real_etf.yaml --out runs/real_hmm`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness (public) |
| `GET /v1/regime` | latest filtered regime probabilities |
| `POST /v1/backtests`, `GET /v1/jobs/{id}` | async baseline backtest + polling |
| `POST /v1/research` | tool-calling research agent (needs an LLM configured) |
| `GET /v1/approvals`, `POST /v1/approvals/{id}/decision` | human-in-the-loop for agent proposals |
| `WS /ws/replay` | streamed NAV replay (header `X-API-Key`) |

Security posture: constant-time key comparison, fail-closed when no keys configured, per-key token
bucket, schema-validated tool arguments, retrieved text treated as untrusted data (sanitised and
delimited), read-only tools plus an approval gate on the only action tool. The agent **cannot trade**.

## Results (real data, `configs/real_etf.yaml`)

Universe: SPY, QQQ, IWM, EFA, TLT, GLD (Yahoo adjusted close, 2005-2026). Expanding walk-forward, 756-day
train, 126 validation, 252 test, 5-day embargo, 10 bps cost, 3 seeds, 25 PPO iterations. Out-of-sample
spans 4,284 contiguous days. Net of costs, long-only; 95% bootstrap CI on Sharpe.

| strategy | Sharpe (95% CI) | CAGR | max DD |
|---|---|---|---|
| cash (3%) | 0.00 | 3.0% | 0.00 |
| equal-weight, rebalanced | 0.70 (0.28, 1.13) | 11.7% | 0.26 |
| equal-weight, buy-hold | 0.71 (0.30, 1.15) | 11.6% | 0.27 |
| random policy | -0.99 (-1.43, -0.57) | -9.2% | 0.84 |
| **marl_mappo** (HMM regime) | 0.65 (0.22, 1.09) | 7.1% | 0.13 |
| EW vol-matched to MARL | 0.71 (0.30, 1.15) | 7.6% | 0.13 |

Regime ablation (same pipeline, marl_mappo Sharpe): HMM 0.653, no regime 0.659, shuffled regime 0.663.

Reading, without spin:
- **No edge is demonstrated.** MARL's Sharpe is slightly below equal-weight buy-hold and inside its CI. The
  policy behaves like a de-levered equal-weight portfolio: half the drawdown, lower return. A vol-matched
  equal-weight portfolio gets the same drawdown with the same Sharpe as plain equal-weight.
- **The regime feature adds nothing here.** Removing it or shuffling it in time changes Sharpe by about
  0.01, far below seed noise, so the HMM signal is not what drives the policy.
- The random policy losing money confirms that costs and the environment bite as intended.
- Caveats: one historical path, six US-centric liquid ETFs chosen with hindsight, Yahoo adjusted prices,
  a short PPO budget, no hyperparameter search, and 17 folds rather than independent experiments.
  DSR is not reported because only one configuration family was tried.

Reproduce: `python scripts/fetch_yahoo.py`, then `marlfin-walkforward --config configs/real_etf.yaml
--regime-mode {hmm|none|shuffled} --out runs/real_<mode>`.

## Roadmap vs. the "AI Engineer" areas

| Area | Status |
|---|---|
| Programming, typing, testing, CI | Done: typed package, pytest, ruff, GitHub Actions |
| Math / ML, evaluation rigour | Done: leak-free pipeline, bootstrap CI, PSR/DSR, ablations |
| Data engineering | Partial: causal features, CSV loader, jump report. Next: ingestion jobs, Parquet store, data-quality checks |
| Deep learning / RL | Done: MAPPO (PyTorch). Next: attention encoder over assets, hyperparameter sweeps |
| LLM APIs | Done: provider-agnostic client with retries, structured output |
| Prompt / context engineering | Done: system prompt, delimiting, budgeted tool output |
| Embeddings / RAG | Done: hybrid BM25 + dense + RRF, golden-set metrics. Next: real embedding model (`SentenceTransformerEmbedder` wired, not default), cross-encoder reranker |
| Agents | Done: tool-calling loop, step budget, output repair, approvals. Next: LangGraph state machine for multi-step workflows |
| Frameworks | Intentionally hand-rolled to keep behaviour inspectable. Next: LangGraph / Pydantic AI adapters |
| Evaluation / fine-tuning | Partial: retrieval and agent tests. Next: LLM-judge eval set, LoRA fine-tune of a small model |
| Backend | Partial: FastAPI, auth, rate limit, WebSocket, PostgreSQL-ready job/approval store, Redis shared limiter. Next: Alembic, job queue, OAuth/JWT |
| AI infra / MLOps | Next: vLLM/SGLang serving, quantisation, OpenTelemetry tracing, experiment tracking, model registry |
| Cloud / DevOps | Partial: Dockerfile, compose, CI. Next: Kubernetes manifests, AWS deployment, CD |
| AI security | Partial: injection guardrails, least-privilege tools, human approval. Next: red-team suite, secret scanning, audit log |
| Real-world project | This repository, extended with real market data |
