# ADR 0006: Evidence-gated allocation (implemented, not enabled)

Status: accepted as a research tool. No candidate is promoted by the live system.

## Context

Every candidate strategy so far fails to beat buy-and-hold equal weight with statistical support (ADR 0005).
The question for a live system is when, if ever, a strategy may take capital from the benchmark.

## Decision

`marlfin.evaluation.sequential` provides an anytime-valid gate. It holds the benchmark unless:

- a Robbins normal-mixture confidence sequence (valid under continuous monitoring) for the strategy's risk-matched excess
  return has a lower bound above 0, and
- the trailing 252-day mean of that excess is still above 0 (decay check).

Risk matching dilutes the benchmark with cash to the strategy's causal running volatility, so de-risking alone is not an edge.
Tests cover false-promotion rate under a heavy-tailed null (<= 7% at alpha 5%), power, and causality.

## Evidence (`scripts/research_gated.py`, 9 candidates, 2005-2026, 20 bps per switch)

- The gate never promoted any candidate, at alpha 5% or 20%, in the full sample or either half. The gated portfolio is
  therefore identical to buy-and-hold: Sharpe 0.76, CAGR 10.3%, max drawdown 34.9%.
- The same sequential bound needs roughly 11 years to certify a true information ratio of 1.0 and about 46 years for 0.5.
  A weaker edge cannot be certified on this horizon.

## Consequences

- The gate guarantees it will not chase noise, at the price of never acting on a modest real edge.
- It is not a performance claim. Any live promotion needs fresh out-of-sample data after the gate fires.