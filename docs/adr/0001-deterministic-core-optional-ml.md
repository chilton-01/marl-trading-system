# ADR 0001: Deterministic core, ML and LLM as optional modules

Status: accepted

## Context
v1 put three RL agents at the centre. On six ETFs the policy did not beat equal-weight buy-and-hold, and a shuffled regime input scored the same as the real one. LLM agents had no defined role.

## Decision
The core loop is deterministic: strategy, overlays, risk, broker. MARL is one selectable strategy. The LLM only explains. Neither is on by default.

## Rationale
"Use the simplest solution that works" and prefer predefined workflows to autonomous agents (Anthropic, Building effective agents). Mean-variance style optimisers are unstable and 1/N is hard to beat (DeMiguel et al. 2009), so candidates are 1/N, inverse-vol, HRP and trend rules.

## Consequences
Components must show value in `/v2/compare` before becoming default. Less impressive on paper, credible in practice.
