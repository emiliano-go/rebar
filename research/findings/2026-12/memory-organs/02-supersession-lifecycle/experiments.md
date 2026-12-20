# Experiments - Lifecycle state machine

## E1 (plan) - lifecycle vs overwrite vs append-only on Rebar's memory

**Hypothesis.** Making lifecycle state explicit and resolving at query time
improves state-tracking and contradiction accuracy over (a) append-only retrieval
and (b) LLM-decided in-place overwrite, without losing historical answers.

**Data.**

- LongMemEval-S `knowledge-update`, `temporal-reasoning`, `multi-session` slices
  (500 questions total; use the official per-type split).
- MemoryAgentBench `FactConsolidation` single-hop and multi-hop, reported
  separately.
- A synthetic 200-episode stream with typed events: update, revert, retract,
  merge, same-name-different-entity, unresolved contradiction.

**Conditions.**

| id | policy |
|---|---|
| A | append-only, top-k similarity |
| B | in-place overwrite (LLM decides) |
| C | version chain, current view only |
| D | C + relation-aware evidence units (supersedes/supports/contradicts, 2-hop) |
| E | D + history on demand (`as_of` query) |

**Metrics.** Answer accuracy; stale-value leakage (answer contains a superseded
value); current-value recall; historical-question accuracy; evidence coverage
(does the packed context contain all gold turns); context tokens; latency.

**Controls.**

- Equal retrieval budget across conditions (see finding 05; comparing a 26-slot
  method to a 20-slot baseline manufactures a gain).
- Same reader, prompt, judge for all conditions; report judge identity and a
  second judge for any claim of a gap.
- Item-disjoint dev/test split; no oracle fields in the prompt.

**Leakage checks.** Lifecycle transitions are generated from the episode script,
not from benchmark gold. For LongMemEval, verify that no answer string appears in
injected metadata; run a no-history and a random-history control per the
benchmark's own protocol.

**Predictions from the papers.**

1. B loses on historical questions (LEDGER: Mem0 answers 27/93 historical
   questions vs 69 for the ledger).
2. A and B produce more stale-value answers under reversal than D (TEPA: 0.210
   vs 0.950).
3. D improves contradiction and abstention categories most; knowledge-update
   improves least (MemoryLACE).
4. Multi-hop conflict resolution improves least or not at all (LongMemOS CR-MH
   10%).

## E2 (plan) - propagation depth sweep

For D, sweep expansion depth 0/1/2/3 and the relation set. Measure coverage vs
distractor growth. Expected: depth 1 captures most single-hop wins; depth 2 helps
multi-session but adds noise; depth 3 hurts. This directly probes 2610.09193's
"unreachable gold" split.

## E3 (plan) - deletion compliance

Issue 50 deletion requests, 25 explicit (value given) and 25 description-only.
Check the deleted value in (i) the packed context and (ii) the final answer, for
A-E. LEDGER's finding predicts A and B leak, E does not.
