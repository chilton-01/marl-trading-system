"""SQL persistence for backtest jobs and trade-approval proposals (SQLAlchemy Core).

The same code targets SQLite (tests/local) and PostgreSQL (docker-compose) via MARLFIN_DATABASE_URL.
Decisions are applied with a conditional UPDATE so two concurrent reviewers cannot both win.
"""

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, MetaData, String, Table, Text, create_engine, insert, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from marlfin.agents.approvals import Proposal

metadata = MetaData()

jobs_table = Table(
    "jobs",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("status", String(16), nullable=False),
    Column("result", Text, nullable=True),
    Column("error", String(128), nullable=True),
    Column("created_at", String(40), nullable=False),
)

proposals_table = Table(
    "proposals",
    metadata,
    Column("id", String(32), primary_key=True),
    Column("weights", Text, nullable=False),
    Column("rationale", Text, nullable=False),
    Column("status", String(16), nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("decided_by", String(64), nullable=True),
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_engine(url: str) -> Engine:
    if url.startswith("postgresql://"):  # use the psycopg 3 driver we ship
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    if url.startswith("sqlite") and ":memory:" in url:
        engine = create_engine(
            url, connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
    else:
        engine = create_engine(url, pool_pre_ping=True)
    metadata.create_all(engine)
    return engine


class SqlJobStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def create(self) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self.engine.begin() as c:
            c.execute(insert(jobs_table).values(id=job_id, status="running", created_at=_now()))
        return job_id

    def finish(self, job_id: str, result: dict) -> None:
        with self.engine.begin() as c:
            c.execute(
                update(jobs_table)
                .where(jobs_table.c.id == job_id)
                .values(status="done", result=json.dumps(result))
            )

    def fail(self, job_id: str, error: str) -> None:
        with self.engine.begin() as c:
            c.execute(
                update(jobs_table)
                .where(jobs_table.c.id == job_id)
                .values(status="failed", error=error[:128])
            )

    def get(self, job_id: str) -> dict | None:
        with self.engine.connect() as c:
            row = c.execute(select(jobs_table).where(jobs_table.c.id == job_id)).mappings().first()
        if row is None:
            return None
        out: dict = {"status": row["status"]}
        if row["result"] is not None:
            out["result"] = json.loads(row["result"])
        if row["error"] is not None:
            out["error"] = row["error"]
        return out


class MemoryJobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}

    def create(self) -> str:
        job_id = uuid.uuid4().hex[:12]
        self._jobs[job_id] = {"status": "running"}
        return job_id

    def finish(self, job_id: str, result: dict) -> None:
        self._jobs[job_id] = {"status": "done", "result": result}

    def fail(self, job_id: str, error: str) -> None:
        self._jobs[job_id] = {"status": "failed", "error": error}

    def get(self, job_id: str) -> dict | None:
        return self._jobs.get(job_id)


class SqlApprovalQueue:
    """Drop-in replacement for the in-memory ApprovalQueue, durable across restarts."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @staticmethod
    def _to_proposal(row) -> Proposal:
        return Proposal(
            id=row["id"],
            weights=json.loads(row["weights"]),
            rationale=row["rationale"],
            status=row["status"],
            created_at=row["created_at"],
            decided_by=row["decided_by"],
        )

    def propose(self, weights: dict[str, float], rationale: str) -> Proposal:
        p = Proposal(uuid.uuid4().hex[:12], weights, rationale)
        with self.engine.begin() as c:
            c.execute(
                insert(proposals_table).values(
                    id=p.id,
                    weights=json.dumps(weights),
                    rationale=rationale,
                    status=p.status,
                    created_at=p.created_at,
                )
            )
        return p

    def list(self, status: str | None = None) -> list[Proposal]:
        q = select(proposals_table).order_by(proposals_table.c.created_at)
        if status is not None:
            q = q.where(proposals_table.c.status == status)
        with self.engine.connect() as c:
            return [self._to_proposal(r) for r in c.execute(q).mappings()]

    def decide(self, proposal_id: str, approve: bool, reviewer: str) -> Proposal:
        new_status = "approved" if approve else "rejected"
        with self.engine.begin() as c:
            res = c.execute(
                update(proposals_table)
                .where(proposals_table.c.id == proposal_id, proposals_table.c.status == "pending")
                .values(status=new_status, decided_by=reviewer)
            )
            row = c.execute(
                select(proposals_table).where(proposals_table.c.id == proposal_id)
            ).mappings().first()
        if row is None:
            raise KeyError(proposal_id)
        if res.rowcount == 0:
            raise ValueError(f"proposal already {row['status']}")
        return self._to_proposal(row)
