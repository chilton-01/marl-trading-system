"""Persistence tests: SQL stores (SQLite stands in for Postgres) and the Redis limiter (fakeredis)."""

import time

import fakeredis
import pytest
from fastapi.testclient import TestClient

from marlfin.api.main import create_app
from marlfin.config import ServiceSettings
from marlfin.data.panel import synthetic_panel
from marlfin.storage.redis_limiter import RedisRateLimiter
from marlfin.storage.sql import SqlApprovalQueue, SqlJobStore, make_engine


def test_proposals_survive_a_restart(tmp_path):
    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    q1 = SqlApprovalQueue(make_engine(url))
    p = q1.propose({"SPY": 0.6, "TLT": 0.4}, "rebalance")
    q2 = SqlApprovalQueue(make_engine(url))  # new engine == process restart
    got = q2.list("pending")
    assert [x.id for x in got] == [p.id]
    assert got[0].weights == {"SPY": 0.6, "TLT": 0.4}


def test_decide_is_single_winner_and_validates(tmp_path):
    q = SqlApprovalQueue(make_engine(f"sqlite:///{tmp_path / 'db.sqlite'}"))
    p = q.propose({"SPY": 1.0}, "x")
    assert q.decide(p.id, True, "alice").status == "approved"
    with pytest.raises(ValueError):
        q.decide(p.id, False, "bob")  # second decision must not overwrite the first
    assert q.list("approved")[0].decided_by == "alice"
    with pytest.raises(KeyError):
        q.decide("nope", True, "alice")


def test_job_store_lifecycle(tmp_path):
    s = SqlJobStore(make_engine(f"sqlite:///{tmp_path / 'db.sqlite'}"))
    jid = s.create()
    assert s.get(jid) == {"status": "running"}
    s.finish(jid, {"sharpe": 1.5})
    assert s.get(jid) == {"status": "done", "result": {"sharpe": 1.5}}
    j2 = s.create()
    s.fail(j2, "ValueError")
    assert s.get(j2) == {"status": "failed", "error": "ValueError"}
    assert s.get("missing") is None


def test_redis_limiter_blocks_then_isolates_identities():
    lim = RedisRateLimiter(fakeredis.FakeRedis(), per_minute=3)
    assert [lim.allow("a")[0] for _ in range(3)] == [True, True, True]
    ok, retry = lim.allow("a")
    assert not ok and 0 < retry <= 60
    assert lim.allow("b")[0]  # other identity unaffected


def test_redis_limiter_counter_always_has_ttl():
    r = fakeredis.FakeRedis()
    RedisRateLimiter(r, per_minute=1).allow("a")
    assert 0 < r.ttl("marlfin:rl:a") <= 60


def test_api_with_database_persists_jobs_and_approvals(tmp_path):
    url = f"sqlite:///{tmp_path / 'api.sqlite'}"
    s = ServiceSettings(api_keys=["k"], rate_limit_per_min=1000, database_url=url)
    app = create_app(s, panel=synthetic_panel(4, 400, 1)[0])
    c = TestClient(app)
    h = {"x-api-key": "k"}
    jid = c.post("/v1/backtests", json={"strategy": "equal_weight_buy_hold", "days": 60}, headers=h).json()["job_id"]
    for _ in range(50):
        job = c.get(f"/v1/jobs/{jid}", headers=h).json()
        if job["status"] != "running":
            break
        time.sleep(0.1)
    assert job["status"] == "done"
    # a second app instance on the same DB sees the job (state is not in process memory)
    c2 = TestClient(create_app(s, panel=synthetic_panel(4, 400, 1)[0]))
    assert c2.get(f"/v1/jobs/{jid}", headers=h).json()["status"] == "done"
