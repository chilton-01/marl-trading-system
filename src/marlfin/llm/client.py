"""Provider-agnostic LLM interface.

`OpenAICompatibleClient` speaks the Chat Completions wire format, which OpenAI, Azure OpenAI,
vLLM, SGLang and Ollama all serve, so self-hosted inference is a base-URL change.
`FakeLLM` replays scripted responses for deterministic tests.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as produced by the model


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


class OpenAICompatibleClient:
    def __init__(self, base_url: str, api_key: str = "", model: str = "gpt-4o-mini",
                 timeout_s: float = 60.0, max_retries: int = 3,
                 transport: httpx.BaseTransport | None = None):  # fmt: skip
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers,
                                  timeout=timeout_s, transport=transport)  # fmt: skip
        self.model, self.max_retries = model, max_retries

    def complete(self, messages, tools=None, json_schema=None) -> LLMResponse:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            body["tools"] = tools
        if json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema, "strict": False},
            }
        t0 = time.time()
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.post("/chat/completions", json=body)
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise LLMError(f"transport error: {e}") from e
            else:
                if resp.status_code < 400:
                    return self._parse(resp.json(), time.time() - t0)
                retryable = resp.status_code in (429, 500, 502, 503, 504)
                if not retryable or attempt == self.max_retries:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            time.sleep(min(2**attempt * 0.5, 8.0))
        raise LLMError("unreachable")

    @staticmethod
    def _parse(data: dict, latency: float) -> LLMResponse:
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise LLMError("malformed completion payload") from e
        calls = [
            ToolCall(tc["id"], tc["function"]["name"], tc["function"].get("arguments") or "{}")
            for tc in msg.get("tool_calls") or []
        ]
        usage = data.get("usage", {})
        return LLMResponse(msg.get("content"), calls, usage.get("prompt_tokens", 0),
                           usage.get("completion_tokens", 0), latency)  # fmt: skip


class FakeLLM:
    """Replays scripted responses and records every request for assertions."""

    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def complete(self, messages, tools=None, json_schema=None) -> LLMResponse:
        self.requests.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        if not self.script:
            raise LLMError("FakeLLM script exhausted")
        return self.script.pop(0)
