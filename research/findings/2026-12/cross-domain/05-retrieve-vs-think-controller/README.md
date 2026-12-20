# Decide when to cross the evidence boundary, and expose the actions

Status: synthesis of 3 papers.
Themes: retrieval-augmented generation, modular specialization, planning/search.

## Cross-paper findings

1. **Retrieval should be a decision, not a default action.** `2601.08747` (EvoCtx)
   estimates the semantic gap between the reasoning state and the accumulated
   evidence and alternates between RETRIEVE (cross the boundary) and THINK (reorganize
   within it). On 2WikiMultihopQA / HotpotQA it reaches 46.2 / 49.1 EM, against the
   best adaptive baseline (DRAGIN) 40.6 / 39.8; on MultiHop-RAG 74.6 EM against
   59.8 for IterDRAG. Fixed iterative retrieval saturates context with weakly relevant
   evidence.
2. **Black-box retrieval limits what an agent can do.** `2510.27566` (Interact-RAG)
   replaces query-only access with interaction primitives: multi-faceted retrieval
   (semantic + exact, adaptive fusion weights), anchored matching on a specific
   entity, and context shaping (retain/drop documents, change scope). A
   planner/reasoner/executor workflow synthesizes trajectories, then SFT + RL trains
   an end-to-end agent; +22.5% relative over advanced RAG baselines across six
   benchmarks.
3. **Final success hides non-executable trajectories.** `2610.40444` defines prefix
   executability (every prefix must remain executable under tool schemas,
   preconditions and data dependencies) with metrics PEC, First-Error Depth,
   Trajectory Executability Rate, horizon-normalized AUC-PEC and Recovery Rate.
   Plan-conditioned agents can have higher final success yet substantially lower
   TER/AUC-PEC.

## Candidate mechanism for Rebar

**Boundary controller + typed action head + prefix gate.**

- Controller head: predict `gap = f(reasoning_state, evidence_state)` and choose
  among {THINK, RETRIEVE(query), CALL(tool), VERIFY(prefix)}. Train with a small
  supervised set of successful trajectories (from Rebar's deterministic tools) and
  calibrate the gap threshold.
- Typed actions: expose the Rust organs' internal state as structured actions
  (exact-match search, anchored entity lookup, filter by field, re-scope), not one
  opaque `search` call. Return typed metadata, not only text.
- Prefix gate: before emitting any tool call, run a cheap deterministic
  executability check (schema, types, required args, state preconditions). This is
  nearly free in Rust and directly targets BFCL's multi-turn and AST categories.

Expected effect: **BFCL large positive** (the gate removes invalid calls, typed
actions improve argument construction), **LME moderate positive** (fewer wasted
retrieval hops, better evidence tracking). Risks: the controller can under-retrieve
(the paper's own motivation), and extra actions increase sequence length.

## Experiments

See experiments.md: a BFCL prefix-executability re-scoring of Rebar's current
trajectories, and an offline controller-calibration study using logged retrieval
decisions. Neither needs a GPU.
