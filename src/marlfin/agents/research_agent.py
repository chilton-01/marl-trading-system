"""Tool-calling research agent: bounded loop, schema-validated output, full trace."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from marlfin.agents.guardrails import SYSTEM_PROMPT
from marlfin.agents.tools import ToolRegistry
from marlfin.llm.client import LLMClient, LLMError


class ResearchReport(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: Literal["low", "medium", "high"] = "low"


class AgentResult(BaseModel):
    report: ResearchReport
    steps: list[dict]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    completed: bool = True


def _parse_report(text: str | None) -> ResearchReport | None:
    if not text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`").removeprefix("json").strip()
    try:
        return ResearchReport.model_validate(json.loads(s))
    except (json.JSONDecodeError, ValidationError):
        return None


class ResearchAgent:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, max_steps: int = 6):
        self.llm, self.tools, self.max_steps = llm, tools, max_steps

    def run(self, question: str) -> AgentResult:
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question[:2000]},
        ]
        steps: list[dict] = []
        ptok = ctok = 0
        schema = ResearchReport.model_json_schema()
        repaired = False

        for _ in range(self.max_steps):
            try:
                resp = self.llm.complete(messages, tools=self.tools.specs(), json_schema=schema)
            except LLMError as e:
                steps.append({"type": "llm_error", "error": str(e)})
                break
            ptok += resp.prompt_tokens
            ctok += resp.completion_tokens

            if resp.tool_calls:
                messages.append({
                    "role": "assistant", "content": resp.content,
                    "tool_calls": [
                        {"id": c.id, "type": "function",
                         "function": {"name": c.name, "arguments": c.arguments}}
                        for c in resp.tool_calls
                    ],
                })  # fmt: skip
                for c in resp.tool_calls:
                    obs, ok = self.tools.execute(c.name, c.arguments)
                    steps.append({"type": "tool", "name": c.name, "args": c.arguments, "ok": ok})
                    messages.append({"role": "tool", "tool_call_id": c.id,
                                     "content": json.dumps(obs)[:6000]})  # fmt: skip
                continue

            report = _parse_report(resp.content)
            if report is not None:
                steps.append({"type": "final"})
                return AgentResult(report=report, steps=steps, prompt_tokens=ptok,
                                   completion_tokens=ctok)  # fmt: skip
            if not repaired:
                repaired = True
                steps.append({"type": "repair"})
                messages.append({"role": "assistant", "content": resp.content or ""})
                messages.append({"role": "user",
                                 "content": "Return only valid JSON matching the required schema."})  # fmt: skip
                continue
            break

        fallback = ResearchReport(
            answer="Unable to produce a validated answer within the step budget.", confidence="low"
        )
        return AgentResult(report=fallback, steps=steps, prompt_tokens=ptok,
                           completion_tokens=ctok, completed=False)  # fmt: skip
