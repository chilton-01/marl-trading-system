"""v2 trading API: engine control, runtime feature flags, compare, briefing, WebSocket stream, dashboard.

NB: no `from __future__ import annotations` here; FastAPI resolves the local `Auth` alias eagerly.
"""

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from marlfin.api.security import check_key
from marlfin.config import ServiceSettings
from marlfin.data.panel import MarketPanel
from marlfin.llm.client import LLMClient
from marlfin.trading.briefing import briefing
from marlfin.trading.compare import compare
from marlfin.trading.engine import TradingEngine
from marlfin.trading.feed import YahooLiveFeed
from marlfin.trading.flags import FeatureDecisions, FlagError
from marlfin.trading.strategies import MarketContext

UI_PATH = Path(__file__).with_name("ui.html")


class FlagValue(BaseModel):
    value: Any


class ResetRequest(BaseModel):
    days: int | None = Field(default=None, ge=30, le=2000)


class RunRequest(BaseModel):
    interval_ms: int = Field(default=500, ge=50, le=10_000)


class Runner:
    """Steps the engine in the background. Only affects replay/live pacing, never decisions."""

    def __init__(self, engine: TradingEngine):
        self.engine = engine
        self.task: asyncio.Task | None = None
        self.interval = 0.5

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def start(self, interval_s: float) -> None:
        self.interval = interval_s
        if not self.running:
            self.task = asyncio.get_running_loop().create_task(self._loop())

    def stop(self) -> None:
        if self.running:
            self.task.cancel()
        self.task = None

    async def _loop(self) -> None:
        while True:
            res = await asyncio.to_thread(self.engine.step)
            if res["status"] != "ok":
                await asyncio.sleep(max(self.interval, 5.0) if self.engine.flags.live_feed else 0)
                if not self.engine.flags.live_feed:
                    return
            else:
                await asyncio.sleep(self.interval)


def build_trading_router(
    auth,
    settings: ServiceSettings,
    flags: FeatureDecisions,
    panel: MarketPanel,
    llm: LLMClient | None,
    live_feed: YahooLiveFeed,
) -> APIRouter:
    ctx = MarketContext(panel)
    engine = TradingEngine(ctx, flags, live_feed=live_feed,
                           marl_checkpoint=settings.marl_checkpoint or None,
                           replay_days=settings.replay_days)  # fmt: skip
    runner = Runner(engine)
    compare_cache: dict[tuple, dict] = {}
    router = APIRouter()
    Auth = Annotated[str, Depends(auth)]

    def view() -> dict:
        return {**engine.state(), "running": runner.running, "interval_ms": int(runner.interval * 1000),
                "live_feed": flags.live_feed}  # fmt: skip

    @router.get("/v2/state")
    def get_state(_: Auth) -> dict:
        return view()

    @router.get("/v2/curve")
    def get_curve(_: Auth, limit: int = 1000) -> list[dict]:
        return engine.equity_curve(max(1, min(limit, 5000)))

    @router.get("/v2/orders")
    def get_orders(_: Auth, limit: int = 100) -> list[dict]:
        return engine.orders(max(1, min(limit, 1000)))

    @router.get("/v2/flags")
    def get_flags(_: Auth) -> list[dict]:
        return flags.store.snapshot()

    @router.get("/v2/flags/audit")
    def get_audit(_: Auth, limit: int = 100) -> list[dict]:
        return flags.store.audit(max(1, min(limit, 500)))

    @router.put("/v2/flags/{name}")
    def set_flag(name: str, body: FlagValue, who: Auth) -> dict:
        if name not in flags.store.defs:
            raise HTTPException(404, "unknown flag")
        if name == "strategy.active" and body.value not in engine.strategies:
            raise HTTPException(409, f"strategy {body.value!r} is not available")
        try:
            entry = flags.store.set(name, body.value, actor=who)
        except FlagError as e:
            raise HTTPException(422 if "locked" not in str(e) else 403, str(e)) from None
        if name == "engine.kill_switch" and entry["new"]:
            engine.pending = None
        compare_cache.clear()
        return entry

    @router.post("/v2/engine/step")
    def step(_: Auth, n: int = 1) -> dict:
        out: dict = {}
        for _i in range(max(1, min(n, 500))):
            out = engine.step()
            if out["status"] != "ok":
                break
        return {"last": out, "state": view()}

    @router.post("/v2/engine/reset")
    async def reset(body: ResetRequest, _: Auth) -> dict:
        runner.stop()
        await asyncio.to_thread(engine.reset, body.days)
        return view()

    @router.post("/v2/engine/run")
    async def run(body: RunRequest, _: Auth) -> dict:
        runner.start(body.interval_ms / 1000)
        return view()

    @router.post("/v2/engine/pause")
    async def pause(_: Auth) -> dict:
        runner.stop()
        return view()

    @router.post("/v2/engine/flatten")
    def flatten(who: Auth) -> dict:
        engine.flatten(who)
        return view()

    @router.post("/v2/engine/poll")
    def poll(_: Auth) -> dict:
        if not flags.live_feed:
            raise HTTPException(409, "feed.live flag is off")
        return {"new_bars": engine.poll(), "state": view()}

    @router.get("/v2/events")
    def events(_: Auth, limit: int = 100) -> list[dict]:
        return list(engine.events)[-max(1, min(limit, 300)) :]

    @router.get("/v2/compare")
    async def get_compare(_: Auth, days: int = 504, overrides: str = "") -> dict:
        if not 60 <= days <= 3000:
            raise HTTPException(422, "days must be 60..3000")
        key = (days, overrides, ctx.n_days)
        if key not in compare_cache:
            notes = {"marl_mappo": engine.marl_note or ""}
            try:
                compare_cache[key] = await asyncio.to_thread(
                    compare, ctx, days, engine.strategies, overrides, None, notes
                )
            except (FlagError, KeyError) as e:
                raise HTTPException(422, f"bad overrides: {e}") from None
        return compare_cache[key]

    @router.get("/v2/briefing")
    def get_briefing(_: Auth) -> dict:
        return briefing(engine.state(), llm, flags.llm_briefing)

    @router.websocket("/ws/stream")
    async def stream(ws: WebSocket) -> None:
        """First message must be {"api_key": "..."}: browsers cannot set headers on WebSockets."""
        await ws.accept()
        try:
            hello = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=5))
            ident = check_key(hello.get("api_key") if isinstance(hello, dict) else None,
                              settings.api_keys)  # fmt: skip
        except (TimeoutError, ValueError, WebSocketDisconnect):
            ident = None
        if ident is None:
            await ws.close(code=1008)
            return
        last = ""
        try:
            while True:
                payload = json.dumps(view(), sort_keys=True)
                if payload != last:
                    await ws.send_text(payload)
                    last = payload
                await asyncio.sleep(0.3)
        except WebSocketDisconnect:
            return

    @router.get("/ui", response_class=HTMLResponse)
    def ui() -> str:
        return UI_PATH.read_text(encoding="utf-8")

    return router
