import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from marlfin.api.main import create_app
from marlfin.config import ServiceSettings
from marlfin.data.panel import synthetic_panel
from marlfin.llm.client import FakeLLM, LLMResponse
from marlfin.trading.briefing import briefing, facts, template
from marlfin.trading.feed import YahooLiveFeed

H = {"X-API-Key": "k"}


@pytest.fixture()
def client():
    app = create_app(ServiceSettings(api_keys=["k"], rate_limit_per_min=100_000, replay_days=100),
                     panel=synthetic_panel(4, 800, 5)[0])  # fmt: skip
    return TestClient(app)


def test_v2_requires_auth(client):
    for path in ("/v2/state", "/v2/flags", "/v2/compare", "/v2/briefing"):
        assert client.get(path).status_code == 401
    assert client.put("/v2/flags/engine.kill_switch", json={"value": True}).status_code == 401


def test_state_and_stepping(client):
    s0 = client.get("/v2/state", headers=H).json()
    r = client.post("/v2/engine/step?n=5", headers=H).json()
    assert r["state"]["cursor"] == s0["cursor"] + 5
    assert len(client.get("/v2/curve", headers=H).json()) == 6
    assert client.get("/v2/orders", headers=H).json()


def test_flag_put_is_audited_and_affects_engine(client):
    r = client.put("/v2/flags/strategy.active", headers=H, json={"value": "hrp"})
    assert r.status_code == 200 and r.json()["new"] == "hrp"
    assert client.post("/v2/engine/step", headers=H).json()["state"]["strategy"] == "hrp"
    audit = client.get("/v2/flags/audit", headers=H).json()
    assert audit[-1]["flag"] == "strategy.active" and audit[-1]["actor"]


def test_flag_errors(client):
    assert client.put("/v2/flags/llm.require_human_approval", headers=H, json={"value": False}).status_code == 403
    assert client.put("/v2/flags/strategy.active", headers=H, json={"value": "bogus"}).status_code == 409
    assert client.put("/v2/flags/nope", headers=H, json={"value": True}).status_code == 404
    assert client.put("/v2/flags/engine.kill_switch", headers=H, json={"value": "maybe"}).status_code == 422


def test_kill_switch_stops_orders_and_flatten_exits(client):
    client.post("/v2/engine/step?n=3", headers=H)
    n = len(client.get("/v2/orders?limit=1000", headers=H).json())
    client.put("/v2/flags/engine.kill_switch", headers=H, json={"value": True})
    st = client.post("/v2/engine/step?n=5", headers=H).json()["state"]
    assert st["kill_switch"] and st["pending"] is None
    assert len(client.get("/v2/orders?limit=1000", headers=H).json()) == n
    st = client.post("/v2/engine/flatten", headers=H).json()
    assert all(p["shares"] == pytest.approx(0.0, abs=1e-9) for p in st["positions"])


def test_reset_and_run_pause():
    app = create_app(ServiceSettings(api_keys=["k"], rate_limit_per_min=100_000, replay_days=100),
                     panel=synthetic_panel(4, 800, 5)[0])  # fmt: skip
    with TestClient(app) as client:  # keeps one event loop alive for the background runner
        client.post("/v2/engine/step?n=4", headers=H)
        st = client.post("/v2/engine/reset", headers=H, json={}).json()
        assert st["date"] == st["start_date"]
        assert client.post("/v2/engine/run", headers=H, json={"interval_ms": 50}).json()["running"]
        time.sleep(0.5)
        assert client.get("/v2/state", headers=H).json()["cursor"] > st["cursor"]
        assert client.post("/v2/engine/pause", headers=H).json()["running"] is False


def test_compare_endpoint(client):
    r = client.get("/v2/compare?days=100", headers=H)
    assert r.status_code == 200
    body = r.json()
    assert {x["strategy"] for x in body["results"]} == {"equal_weight", "inverse_vol", "hrp", "momentum_trend"}
    assert all(isinstance(x["proven_better"], bool) for x in body["results"])
    assert client.get("/v2/compare?days=5", headers=H).status_code == 422


def test_poll_requires_flag(client):
    assert client.post("/v2/engine/poll", headers=H).status_code == 409


def test_websocket_stream_requires_key_message(client):
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_json({"api_key": "k"})
        assert "equity" in ws.receive_json()
    with pytest.raises(Exception):  # noqa: B017 - server closes with policy violation
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json({"api_key": "wrong"})
            ws.receive_json()


def test_ui_is_served(client):
    r = client.get("/ui")
    assert r.status_code == 200 and "advanced flags" in r.text.lower()


def test_v1_research_is_gated_by_flag():
    app = create_app(ServiceSettings(api_keys=["k"]), llm=FakeLLM([]), panel=synthetic_panel(3, 700, 1)[0])
    r = TestClient(app).post("/v1/research", headers=H, json={"question": "anything at all"})
    assert r.status_code == 503 and "flag" in r.json()["detail"]


# ---------------------------------------------------------------- briefing / feed
def _state():
    c = TestClient(create_app(ServiceSettings(api_keys=["k"], replay_days=60),
                              panel=synthetic_panel(3, 700, 1)[0]))  # fmt: skip
    c.post("/v2/engine/step?n=3", headers=H)
    return c.get("/v2/state", headers=H).json()


def test_briefing_template_and_llm_fallback():
    st = _state()
    assert briefing(st, None, True)["source"] == "template"
    assert "buy-and-hold" in template(facts(st))
    llm = FakeLLM([LLMResponse(content="Short summary.")])
    assert briefing(st, llm, True)["source"] == "llm"
    assert briefing(st, llm, False)["source"] == "template"
    assert briefing(st, FakeLLM([]), True)["fallback_reason"]  # LLMError -> template


def test_yahoo_feed_appends_and_rescales():
    panel = synthetic_panel(2, 300, 1)[0]
    last = panel.close.index[-1]
    sym = panel.symbols
    new_day = last + pd.Timedelta(days=1)

    def fetch(s, start, end):
        scale = 2.0  # provider re-based history after a dividend
        base = panel.close[s].iloc[-1] * scale
        idx = pd.DatetimeIndex([last, new_day])
        return pd.DataFrame({"open": base, "high": [base, base * 1.02], "low": [base, base * 0.98],
                             "close": [base, base * 1.01], "volume": [1.0, 1.0]}, index=idx)  # fmt: skip

    out = YahooLiveFeed(fetch).extend(panel, today=new_day.date())
    assert out.n_days == panel.n_days + 1
    assert out.close.iloc[-1][sym[0]] == pytest.approx(panel.close[sym[0]].iloc[-1] * 1.01)
    assert YahooLiveFeed(lambda s, a, b: fetch(s, a, b).iloc[:1]).extend(panel) is None
