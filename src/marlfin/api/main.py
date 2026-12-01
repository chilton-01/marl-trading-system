"""FastAPI service: regime, backtest jobs, research agent, approvals, streaming replay."""

import asyncio  # NB: no `from __future__ import annotations`; FastAPI resolves the local Auth alias eagerly
from typing import Annotated, Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from marlfin import __version__
from marlfin.agents.approvals import ApprovalQueue
from marlfin.agents.research_agent import AgentResult, ResearchAgent
from marlfin.agents.tools import build_default_registry
from marlfin.api.security import TokenBucket, check_key
from marlfin.api.trading_routes import build_trading_router
from marlfin.config import EnvConfig, ServiceSettings
from marlfin.data.panel import MarketPanel
from marlfin.env.trading_env import MarketData, PortfolioEnv
from marlfin.evaluation.baselines import BASELINES, rollout
from marlfin.evaluation.metrics import summarize
from marlfin.llm.client import LLMClient, OpenAICompatibleClient
from marlfin.pipeline import PanelContext
from marlfin.rag.kb import build_retriever
from marlfin.regime.hmm import REGIME_NAMES, RegimeDetector
from marlfin.storage.redis_limiter import RedisRateLimiter
from marlfin.storage.sql import MemoryJobStore, SqlApprovalQueue, SqlJobStore, make_engine
from marlfin.trading.feed import YahooLiveFeed, load_panel
from marlfin.trading.flags import build_flags


class BacktestRequest(BaseModel):
    strategy: str = Field(default="equal_weight_buy_hold")
    days: int = Field(default=252, ge=30, le=1000)


class ResearchRequest(BaseModel):
    question: str = Field(min_length=5, max_length=1000)


class DecisionRequest(BaseModel):
    approve: bool


def create_app(
    settings: ServiceSettings | None = None,
    llm: LLMClient | None = None,
    panel: MarketPanel | None = None,
    live_feed: YahooLiveFeed | None = None,
) -> FastAPI:
    settings = settings or ServiceSettings.from_env()
    if llm is None and settings.llm_api_key:
        llm = OpenAICompatibleClient(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    panel = panel or load_panel(settings.data_dir)[0]
    flags = build_flags(settings.flags, settings.flags_state_path or None)
    env_cfg = EnvConfig()
    rf = (1 + env_cfg.risk_free_annual) ** (1 / 252) - 1

    ctx = PanelContext(panel)
    detector = RegimeDetector(3, seed=0).fit(ctx.regime_x[ctx.start : int(0.7 * panel.n_days)])
    regime = detector.filter_probs(ctx.regime_x)
    data = MarketData(ctx.features, ctx.fwd_returns, regime, ctx.dates)

    if settings.database_url:
        engine = make_engine(settings.database_url)
        approvals: Any = SqlApprovalQueue(engine)
        jobs: Any = SqlJobStore(engine)
    else:
        approvals = ApprovalQueue()
        jobs = MemoryJobStore()
    if settings.redis_url:
        import redis

        limiter: Any = RedisRateLimiter(
            redis.Redis.from_url(settings.redis_url), settings.rate_limit_per_min
        )
    else:
        limiter = TokenBucket(settings.rate_limit_per_min)
    latest_backtest: dict[str, Any] = {}

    def run_backtest(strategy: str, days: int) -> dict:
        hi = panel.n_days - 1
        env = PortfolioEnv(data, (max(hi - days, ctx.start), hi), env_cfg, random_start=False)
        res = rollout(env, BASELINES[strategy])
        return {"strategy": strategy, **summarize(res.returns, rf, res.turnover, res.exposure)}

    latest_backtest.update(run_backtest("equal_weight_buy_hold", 252))

    def regime_now() -> dict:
        p = regime[-1]
        return {
            "as_of": str(ctx.dates[-1])[:10],
            "probabilities": {n: float(v) for n, v in zip(REGIME_NAMES, p, strict=True)},
            "label": REGIME_NAMES[int(np.argmax(p))],
        }

    agent = None
    if llm is not None:
        registry = build_default_registry(build_retriever(), regime_now, lambda: dict(latest_backtest), approvals)
        agent = ResearchAgent(llm, registry)

    app = FastAPI(title="marlfin", version=__version__)

    def auth(x_api_key: Annotated[str | None, Header()] = None) -> str:
        ident = check_key(x_api_key, settings.api_keys)
        if ident is None:
            raise HTTPException(401, "invalid or missing API key")
        ok, retry = limiter.allow(ident)
        if not ok:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(int(retry) + 1)})
        return ident

    Auth = Annotated[str, Depends(auth)]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "llm_configured": agent is not None}

    @app.get("/v1/regime")
    def get_regime(_: Auth) -> dict:
        return regime_now()

    @app.post("/v1/backtests", status_code=202)
    async def create_backtest(req: BacktestRequest, _: Auth) -> dict:
        if req.strategy not in BASELINES:
            raise HTTPException(422, f"strategy must be one of {sorted(BASELINES)}")
        job_id = jobs.create()

        async def work() -> None:
            try:
                result = await asyncio.to_thread(run_backtest, req.strategy, req.days)
                jobs.finish(job_id, result)
                latest_backtest.clear()
                latest_backtest.update(result)
            except Exception as e:  # surfaced via job status, not a crashed task
                jobs.fail(job_id, type(e).__name__)

        asyncio.get_running_loop().create_task(work())
        return {"job_id": job_id}

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, _: Auth) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        return job

    @app.post("/v1/research")
    def research(req: ResearchRequest, _: Auth) -> AgentResult:
        if agent is None:
            raise HTTPException(503, "LLM not configured")
        if not flags.llm_research_agent:
            raise HTTPException(503, "research agent disabled by flag llm.research_agent")
        return agent.run(req.question)

    @app.get("/v1/approvals")
    def list_approvals(_: Auth, status: str | None = None) -> list[dict]:
        return [p.__dict__ for p in approvals.list(status)]

    @app.post("/v1/approvals/{proposal_id}/decision")
    def decide(proposal_id: str, req: DecisionRequest, who: Auth) -> dict:
        try:
            return approvals.decide(proposal_id, req.approve, reviewer=who).__dict__
        except KeyError:
            raise HTTPException(404, "unknown proposal") from None
        except ValueError as e:
            raise HTTPException(409, str(e)) from None

    @app.websocket("/ws/replay")
    async def replay(ws: WebSocket, days: int = 60, delay_ms: int = 50) -> None:
        """Stream the equal-weight NAV path day by day (paper replay, no execution)."""
        key = ws.headers.get("x-api-key")
        ident = check_key(key, settings.api_keys)
        if ident is None or not limiter.allow(ident)[0]:
            await ws.close(code=1008)
            return
        await ws.accept()
        days = max(1, min(days, 500))
        delay = max(0, min(delay_ms, 1000)) / 1000
        hi = panel.n_days - 1
        env = PortfolioEnv(data, (max(hi - days, ctx.start), hi), env_cfg, random_start=False)
        obs, _ = env.reset()
        pol = BASELINES["equal_weight_buy_hold"]
        try:
            done = False
            while not done:
                d = str(ctx.dates[env.t])[:10]
                obs, _, term, trunc, info = env.step(pol(obs, env))
                done = term or trunc
                await ws.send_json({"date": d, "nav": info["nav"], "exposure": info["exposure"]})
                await asyncio.sleep(delay)
            await ws.close()
        except WebSocketDisconnect:
            return

    app.include_router(
        build_trading_router(
            auth, settings, flags, panel, llm, live_feed or YahooLiveFeed()
        )
    )
    return app


app = create_app()
