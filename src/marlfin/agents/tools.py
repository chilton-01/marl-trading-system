"""Typed tool registry. Arguments are validated with Pydantic before execution; failures are
returned to the model as error observations instead of crashing the loop."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from marlfin.agents.approvals import ApprovalQueue
from marlfin.agents.guardrails import sanitize_untrusted
from marlfin.rag.retriever import HybridRetriever


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], dict]


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def specs(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.args_model.model_json_schema(),
                },
            }
            for t in self._tools.values()
        ]

    def execute(self, name: str, raw_args: str) -> tuple[dict, bool]:
        """Return (observation, ok)."""
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"unknown tool '{name}'", "available": list(self._tools)}, False
        try:
            args = tool.args_model.model_validate(json.loads(raw_args or "{}"))
        except (json.JSONDecodeError, ValidationError) as e:
            return {"error": f"invalid arguments: {str(e)[:300]}"}, False
        try:
            return tool.fn(args), True
        except Exception as e:  # tool bugs must not kill the agent loop
            return {"error": f"{type(e).__name__}: {str(e)[:200]}"}, False


class SearchArgs(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    k: int = Field(default=3, ge=1, le=5)


class NoArgs(BaseModel):
    pass


class ProposeArgs(BaseModel):
    weights: dict[str, float] = Field(description="target weight per symbol, long-only")
    rationale: str = Field(min_length=10, max_length=1000)

    @field_validator("weights")
    @classmethod
    def _valid(cls, w: dict[str, float]) -> dict[str, float]:
        if not w or any(v < 0 for v in w.values()):
            raise ValueError("weights must be non-empty and non-negative")
        if sum(w.values()) > 1.0 + 1e-9:
            raise ValueError("weights must sum to at most 1 (no leverage)")
        return w


def build_default_registry(
    retriever: HybridRetriever,
    regime_fn: Callable[[], dict],
    backtest_fn: Callable[[], dict],
    approvals: ApprovalQueue,
) -> ToolRegistry:
    def search_docs(a: SearchArgs) -> dict:
        out = []
        for h in retriever.search(a.query, k=a.k):
            text, flagged = sanitize_untrusted(h.chunk.text, h.chunk.id)
            out.append({"doc_id": h.chunk.doc_id, "chunk_id": h.chunk.id, "text": text,
                        "flagged": bool(flagged)})  # fmt: skip
        return {"results": out}

    def propose(a: ProposeArgs) -> dict:
        p = approvals.propose(a.weights, a.rationale)
        return {"proposal_id": p.id, "status": p.status,
                "note": "pending human approval; nothing was executed"}  # fmt: skip

    return ToolRegistry(
        [
            Tool("search_docs", "Search the methodology/risk knowledge base.", SearchArgs, search_docs),
            Tool("get_regime", "Latest market regime probabilities (bear/sideways/bull).",
                 NoArgs, lambda _: regime_fn()),  # fmt: skip
            Tool("get_backtest_summary", "Latest walk-forward out-of-sample metrics.",
                 NoArgs, lambda _: backtest_fn()),  # fmt: skip
            Tool("propose_rebalance", "Propose target weights for human approval. Does not trade.",
                 ProposeArgs, propose),  # fmt: skip
        ]
    )
