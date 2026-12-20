# Experiments - Multi-hop composition

## E1 (run in-house) - hop-level availability audit

On MemoryAgentBench FactConsolidation multi-hop (100 items) with Rebar:

1. For each item, log whether hop-1 evidence, hop-2 evidence, and the final
   answer-bearing statement are in the packed context.
2. Cross-tab: hop1 present x hop2 present x correct.
3. Report the fractions {both present and correct}, {both present and wrong},
   {hop1 only}, {hop2 only}, {neither}.

**Why:** LongMemOS's 30/60 split shows retrieval vs synthesis cannot be
separated from the aggregate. This experiment separates them.

## E2 (run in-house) - hop planner ablation

Conditions: (A) single-shot retrieval; (B) decomposed sub-queries without bridge
carry-over; (C) B with bridge entity carry-over; (D) C + path packing + explicit
aggregation step. Bound at 3 hops.

**Metrics:** per-type accuracy (bridge, compare, count, temporal), path coverage,
hop recall, latency, tokens.

**Controls:** same reader/judge, equal token budget, no oracle entities in the
planner prompt.

## E3 (plan) - unreachable-gold split

Recreate 2610.09193's labeling on Rebar's conflict suite: for each item, can the
gold be reached from the last-write graph? Report accuracy on reachable vs
unreachable items separately for every system variant. Success on the
unreachable split requires history-aware traversal, not better key handling.

## E4 (plan) - aggregation operator test

For count/order/max questions, compare reader-only aggregation vs a deterministic
aggregator over the assembled set. If the deterministic aggregator beats the
reader, the reader is the bottleneck for arithmetic, and the organ should own it.
