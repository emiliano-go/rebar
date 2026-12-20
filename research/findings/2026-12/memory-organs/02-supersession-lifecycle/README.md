# 02 - Memory records need an explicit lifecycle state machine, not a boolean

- **Date:** 2026-12-19
- **Confidence:** high
- **Promise for Rebar:** high (pure deterministic data structure + query rules)

## Claim

A memory entry is not simply present or absent. It has a lifecycle:
`active`, `superseded` (replaced by a newer statement about the same key),
`revoked` (contradicted or invalidated), `merged` (folded into a combined record),
`contradicted` (unresolved conflict, both sides kept), `archived` (historical, only
reachable by explicit time travel), and `erased` (hard deletion with a kind
witness). Retrieval should reconstruct a *relation-aware evidence unit* around the
query - current evidence, historical versions, supporting links, conflicting
links - instead of returning independent snippets. Systems that keep that state
explicitly, and resolve it at query time, consistently beat systems that overwrite
in place or keep an append-only pile.

## Cross-paper evidence

1. **Revocation as state (2608.07429, TEPA).** Active vs revoked-archive, with a
   conflict-key check at write. Full reversal: append-only 0.210, last-write-wins
   0.210, no memory 0.309, TEPA **0.950**; reproduced on file-backed drift (0.203 /
   0.298 / 0.950). On clean single-hop conflict (MAB SH-6k) TEPA matches a strong
   last-write cache, i.e. the win is not extra reasoning, it is correct state.

2. **Active vs superseded at query time (2612.04831, LongMemOS).** Explicit
   `supersedes` edges separate Active from Superseded history while keeping
   time-travel auditability. Result: CR-SH **91.00%** but CR-MH **10.00%** - the
   state machine solves one-hop replacement and fails when authority must travel
   through a bridge.

3. **Sparse local relations beat global graphs (2609.03201, MemoryLACE).** Atomic
   memories plus `merge` / `supersession` / `contradiction` relations, expanded at
   query time into evidence units. BEAM-100K overall: **45.4** vs Hindsight **40.1**
   (Qwen3.5-4B) and **51.9** vs **50.3** (9B); the gain concentrates exactly in
   contradiction resolution (36.6 vs 6.6 at 4B), abstention (88.8 vs 50.0),
   preference, multi-hop and event ordering. StructMemEval: state-tracking 100.00%
   vs Mem-Agent 57.00%, tree-based 100.00% vs 50.00%, overall 52.08% vs 35.00%.
   Runtime on BEAM: 7 h 31 min vs 22 h 30 min (66.6% reduction, 2.99x).
   Counterpoint: knowledge-update barely improves, and recsys is worse
   (8.33% vs 33.00%).

4. **Transitions as first-class retrieval units (2611.10683, TransMem).** Storing
   "preference was refined/contradicted/superseded" records alongside facts, then
   adaptively expanding over them, gives the best overall PersonaMem/PersonaBench
   scores (largest gain 4.84 points; PersonaBench overall F1 24.67 vs LightMem
   22.43 at 8B; 30.38 vs 28.38 at 27B). Flat transition retrieval (54.32/46.92) and
   chronological expansion (53.47/46.51) both fall short of TransMem
   (56.84/48.03), so the *relation + adaptive expansion* matters, not just keeping
   transition text.

5. **Rules decide current value, source trust, deletion (2611.20927, LEDGER).**
   Each fact keeps its source and the period in which it held; explicit rules pick
   the current value. Coding workload: LEDGER+EP 94.3% vs full replay 82.1% and
   Mem0 66.8% on dev seeds; 91.1% vs 83.3% on held-out seeds. Evidence is correct
   in 91.7% of probes vs 21.9% for full replay. Deletion requests by description:
   full replay sent the deleted value to the model in 46 probes, transcript RAG 39,
   Mem0 18, LEDGER 0.

6. **Write-time validation of updates (2607.27834, MemTxn).** An update is only
   committed if its source supports it (Ordered PatchTest), a Temporal Resolver
   picks the visible version, and a snapshot journal restores state after a fault.
   Item-disjoint audit: accepts all 60 supported originals, rejects all 179 hard
   negatives. MAB FactConsolidation: highest mean F1 across 12 answer-model
   configurations, +17.06 to +24.07 points over Dense in five settings.

7. **Revision is append-only, erasure is a separate lifecycle op (2612.28614).**
   Invariant I1: a revision appends with `replaces( v', v )` while "v's content
   payload remains intact"; forgetting/restoring and hard erasure are dedicated
   operations. Conformance-tested in Lean 4 and enforced by a Rust admission layer.

## Recurring mechanism

- Append-only log of statements, each with `(scope, key, value, source, valid_from)`.
- A deterministic projection computes the current view: highest valid source
  priority, then newest `valid_from`, for each key.
- Relations stored explicitly: `supersedes`, `supports`, `contradicts`, `merges`,
  `derived_from`.
- Retrieval expands from hits along relations and labels each item with its
  lifecycle role, so the reader sees "current", "old value", "conflicting claim".
- History is never destroyed by an update; only erasure destroys, and erasure
  leaves a witness so later queries can resolve dangling references.

## Contradictions and failure modes

- Every paper that adds structure reports a category where it loses: MemoryLACE
  loses summarization, temporal intervals, recsys; TransMem loses on some stable
  categories. Structure is not free.
- Multi-hop propagation is unsolved: LongMemOS CR-MH 10%, and 2610.09193 shows a
  third of multi-hop items have gold unreachable from the last-write graph. A
  lifecycle view that only follows direct keys will look correct and fail these.
- LLM-decided updates destroy history: Mem0 overwrites in place and answers only
  27 of 93 historical questions (LEDGER 69, full replay 74).

## Applicability to Rebar

Rebar's deterministic organs can host this directly:

1. **`lifecycle` store organ:** append-only statement log + current-view
   projection + relation table. No model needed for the state machine.
2. **`evidence_unit` assembler:** given query hits, expand 1-2 hops over
   `supersedes`/`supports`/`contradicts`, label roles, return a packed unit under
   budget (this is the MemoryLACE shape).
3. **Rules:** `current_value(key) = argmax(priority(source), valid_from)`; never
   overwrite; `erase` only via explicit lifecycle op with witness.
4. **Fusion:** the mandatory core fusion should consume labeled units, and a
   rule should forbid mixing a superseded value with its active value in the
   same answer context unless the question asks for history.

## Expected gain and risk

- **Expected gain:** big on state-tracking, contradiction, abstention, knowledge
  update. MemoryLACE's category table suggests +5 to +20 overall points on
  BEAM-like suites when the baseline has no lifecycle. For Rebar's current LME
  numbers the realistic expectation is a few EM points plus fewer stale-value
  errors; the multi-hop subset will improve least.
- **Risk:** relation extraction errors create wrong revocation; relation
  expansion can blow the context budget; merged records can lose the detail a
  later question needs. Mitigate with bounded expansion, role labels, and always
  keeping the original record retrievable by id.
- **Benchmark hygiene:** report per-category (especially MAB CR-SH vs CR-MH and
  the reachability split), because aggregates hide exactly the failure this
  finding predicts.
