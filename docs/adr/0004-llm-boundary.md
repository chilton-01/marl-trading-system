# ADR 0004: LLM has no trading authority

Status: accepted

## Context
OWASP Top 10 for LLM Applications 2025 lists prompt injection (LLM01), improper output handling (LLM05), excessive agency (LLM06), misinformation (LLM09) and unbounded consumption (LLM10).

## Decision
The LLM reads a JSON snapshot and returns a schema-validated briefing. Retrieved text is sanitised data. Tools that touch money do not exist for it; `propose_rebalance` writes a pending proposal that a human approves, and the flag that enforces this is locked on. A deterministic template briefing is used when the LLM is off or fails.

## Consequences
The trading loop never waits on, or trusts, a model. Briefing quality depends on the model but safety does not.
