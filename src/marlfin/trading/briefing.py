"""Read-only briefing. A template always works; the LLM only rephrases supplied facts and never places orders."""

from __future__ import annotations

import json

from marlfin.llm.client import LLMClient, LLMError

SYSTEM = (
    "You write a short end-of-day briefing for a paper-trading book. Use ONLY the numbers in the JSON "
    "facts. 3-5 sentences. No predictions and no trade recommendations."
)


def facts(state: dict) -> dict:
    return {
        "date": state["date"], "strategy": state["strategy"],
        "equity": round(state["equity"], 2), "return_pct": round(state["return_pct"], 2),
        "benchmark_return_pct": round(state["bench_return_pct"], 2),
        "drawdown_pct": round(state["drawdown_pct"], 2), "fees_paid": round(state["fees"], 2),
        "cash_pct": round(100 * state["cash"] / state["equity"], 1),
        "positions": {p["symbol"]: round(100 * p["weight"], 1) for p in state["positions"]},
        "risk_events": state["reasons"], "kill_switch": state["kill_switch"],
        "breaker_until": state["breaker_until"],
    }  # fmt: skip


def template(f: dict) -> str:
    gap = f["return_pct"] - f["benchmark_return_pct"]
    held = ", ".join(f"{k} {v}%" for k, v in f["positions"].items() if v >= 0.5) or "no positions"
    parts = [
        f"As of {f['date']} the {f['strategy']} book is worth {f['equity']:,.2f} "
        f"({f['return_pct']:+.2f}% since start) versus {f['benchmark_return_pct']:+.2f}% for buy-and-hold "
        f"equal weight ({gap:+.2f} pts).",
        f"Current drawdown is {f['drawdown_pct']:.2f}%; fees paid so far {f['fees_paid']:,.2f}.",
        f"Holdings: {held}; cash {f['cash_pct']}%.",
    ]
    if f["risk_events"]:
        parts.append("Risk controls active: " + ", ".join(f["risk_events"]) + ".")
    if f["kill_switch"]:
        parts.append("The kill switch is ON; no orders are being placed.")
    return " ".join(parts)


def briefing(state: dict, llm: LLMClient | None, use_llm: bool) -> dict:
    f = facts(state)
    base = template(f)
    if not (use_llm and llm is not None):
        return {"text": base, "source": "template", "facts": f}
    try:
        r = llm.complete([{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": json.dumps(f)}])  # fmt: skip
    except LLMError as e:
        return {"text": base, "source": "template", "facts": f, "fallback_reason": str(e)[:120]}
    if not r.content:
        return {"text": base, "source": "template", "facts": f, "fallback_reason": "empty"}
    return {"text": r.content.strip(), "source": "llm", "facts": f}
