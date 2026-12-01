# ADR 0002: Feature flags with a single decision layer

Status: accepted

## Context
The user needs live toggles between strategies, overlays, feeds and LLM features.

## Decision
Flags are declared in `flags.yaml` (category, type, default, description, owner, expiry, locked). All reads go through `FeatureDecisions`. Runtime changes go through an authenticated API and are written to an audit log. Initial values can come from `MARLFIN_FLAGS`.

## Rationale
Fowler and Hodgson: separate release, experiment, ops and permission toggles; keep decision logic in one place; toggles are inventory with a carrying cost, so each has an owner and expiry; expose state through an endpoint; test the production configuration, new flags on, fallback off, and all on.

## Consequences
Flag count stays small. The permission flag `llm.require_human_approval` is locked. A test fails if a flag is past its expiry.
