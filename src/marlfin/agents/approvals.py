"""Human-in-the-loop approval queue. Approving records a decision; nothing here trades."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Proposal:
    id: str
    weights: dict[str, float]
    rationale: str
    status: str = "pending"  # pending | approved | rejected
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    decided_by: str | None = None


class ApprovalQueue:
    def __init__(self) -> None:
        self._items: dict[str, Proposal] = {}
        self._lock = threading.Lock()

    def propose(self, weights: dict[str, float], rationale: str) -> Proposal:
        p = Proposal(uuid.uuid4().hex[:12], weights, rationale)
        with self._lock:
            self._items[p.id] = p
        return p

    def list(self, status: str | None = None) -> list[Proposal]:
        with self._lock:
            return [p for p in self._items.values() if status in (None, p.status)]

    def decide(self, proposal_id: str, approve: bool, reviewer: str) -> Proposal:
        with self._lock:
            p = self._items.get(proposal_id)
            if p is None:
                raise KeyError(proposal_id)
            if p.status != "pending":
                raise ValueError(f"proposal already {p.status}")
            p.status = "approved" if approve else "rejected"
            p.decided_by = reviewer
            return p
