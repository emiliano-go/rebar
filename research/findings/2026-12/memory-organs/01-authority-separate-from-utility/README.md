# 01 - Authority must be a hard gate, separate from utility ranking

- **Date:** 2026-12-19
- **Confidence:** high on the mechanism, medium on the magnitude for Rebar
- **Promise for Rebar:** high (deterministic organ, no training required)

## Claim

Memory admission is not a ranking problem. Whether a record may be used at all
(authority: is it current, in scope, not revoked, not superseded) is a different
predicate from how useful it is (utility: relevance to this query). When the two are
folded into one score, a sufficiently large relevance score can buy back an
inadmissible record. Any *finite* penalty added to an unnormalized utility score can
be overwhelmed by a monotone reparameterization of that score. Hard exclusion (remove
the candidate) and rank-normalized control are not vulnerable in the same way.

## Cross-paper evidence

1. **Formal separation + measured effect (2609.37474, Authority Before Utility).**
   The paper proves that a fixed finite penalty on an unnormalized utility cannot
   guarantee exclusion under arbitrary positive-affine reparameterization, while
   rank-normalized compensation is scale-invariant. On a held-out set of 185 units
   (28 dependency clusters) with Qwen3-8B, hard exclusion produced **4.04%** balanced
   construct error against **19.66%** for a DEV-tuned finite penalty (lambda = 0.6),
   a paired difference of **15.61 points** (cluster-bootstrap 95% CI [13.07, 18.76]).
   The decomposition matters: current recall differed by only **2.40 points**
   (91.92% vs 89.52%) while forgetting absence differed by **28.83 points**
   (100.00% vs 71.17%). HARD was better on 95 units, tied on 90, and worse on none.

2. **Stale active memory can be worse than no memory (2608.07429, TEPA).** Under a
   full regime reversal over 50 seeds, append-only and last-write-wins memory both
   scored **0.210**, *below* the no-memory control at **0.309**, while revocable
   evidence memory scored **0.950**; the pattern reproduced on real file-backed
   execution (0.203 / 0.298 / 0.950). Keeping a superseded record "available" is not
   neutral: it actively pollutes the prompt.

3. **Obsolete evidence is more harmful than irrelevant evidence (2610.36308).** With
   a frozen prompt and an equal four-statement evidence set, replacing one unrelated
   statement with the obsolete competing statement dropped accuracy from **100% to
   44.6%** (Qwen2.5-7B) and **100% to 87.8%** (Qwen3-14B); all 50 harmful paired flips
   were stale statements. Widening the BM25 budget from 64 to 512 tokens *lowered*
   accuracy from 45% to 32% because the wider window admits more superseded versions.

4. **The benchmark itself is largely an authority-bookkeeping test (2610.09193).** A
   frozen zero-learning resolver that just applies "newest statement about a fact
   wins" answers **80.25%** of MemoryAgentBench Conflict-Resolution items under the
   official metric (74.5% on three held-out fact lists). A further 67 items have a
   released gold that the last-write graph cannot reach but overwritten statements
   would, and long-context models that score 84.7%/82.6% on the rule-solvable items
   score **10.4%/11.9%** on those.

5. **Where authority currently breaks (2612.04831, LongMemOS).** A Rust,
   zero-LLM-write memory OS with explicit supersedes chains and query-time active vs
   superseded resolution still scores only **10.00%** on MemoryAgentBench multi-hop
   conflict resolution (CR-MH, 10/100) while scoring **91.00%** on single-hop
   conflict resolution (CR-SH). The single-hop gate is solved; propagating authority
   across a bridge is not.

6. **Deletion is not retraction (2612.28614).** After retracting a Fact and walking
   all 165 listed descendants, semantic judges still flagged 28 (Haiku) and 23
   (Sonnet) of 69 eligible responses as disclosing forgotten information. Authority
   has to cover derived copies, not only the source record.

## Recurring mechanism

- Maintain an **append-only evidence log** plus a **current-state view**.
- Authority is evaluated as a predicate over `(record, scope, as_of, query)` and is
  **non-compensatory**: inadmissible records are removed from the candidate set
  before any similarity score is computed.
- Supersession is explicit and directional (`supersedes` edges), so history stays
  auditable and time-travel (`as_of`) queries remain possible.
- The hard gate must be paired with a **propagation rule** across derived records
  (summaries, abstractions, graph neighbours) or the gate leaks through copies.

## Contradictions and failure modes

- Hard exclusion can delete evidence that is still needed for "what did I believe
  before?" questions. TEPA and LongMemOS both keep revoked/superseded records in an
  archive reachable by explicit historical queries; the gate is on *default* recall,
  not on the archive.
- The 2609.37474 result is operator-comparison evidence on one model and one
  scorer, and the authors explicitly disclaim a pure "non-compensation" mechanism
  (HARD also frees context slots). The direction is corroborated by TEPA and
  2610.36308, but the exact 15.61-point magnitude should not be transported to Rebar.
- Authority inference from text is fallible: deciding that two statements conflict
  is itself a judgment. False revocation is the main risk (see experiments).

## Applicability to Rebar

Rebar is already organized around deterministic organs, rules, and tools with a
mandatory core fusion. Authority fits that shape better than a learned reranker:

1. Add an **`admissibility` organ** that runs before fusion and returns, per
   candidate, `{admit: bool, authority_class, as_of, reason, supersedes_id}`.
   Fusion receives only admitted candidates; a rule forbids re-admitting them.
2. Implement the current-state view as a deterministic projection over an
   append-only log: keyed by `(scope, entity, relation)`, newest valid statement is
   active, older ones are `superseded` with a pointer, explicit `retracted` for
   deletions. This is the same shape as LongMemOS's supersedes chains and TEPA's
   revoked archive.
3. Propagate authority through derived records with a backward+forward lineage walk
   (2612.28614 shows forward-only deletion misses copies).
4. Expose `as_of` as a first-class query parameter so historical questions are
   answered from the archive rather than from the active set.

## Expected gain and risk

- **Expected gain:** LongMemEval's knowledge-update and temporal slices, and
  MemoryAgentBench Conflict-Resolution, are the natural targets. The evidence
  suggests large headroom there (LongMemOS CR-MH 10%; last-write alone gets 80% of
  CR). For Rebar's LME EM 23.83 / F1 32.97, a +2 to +6 point EM gain on
  update-heavy slices is plausible; the all-question effect is smaller because
  many questions need no authority decision.
- **Risk:** false revocation on ambiguous keys (same entity name, different
  person), and preference questions that ask about the past. Mitigate with scoped
  keys, `as_of`, and a revocation audit log.
- **Not a benchmark hack:** the organ is a general mechanism (validity as state);
  it does not encode benchmark answers, and it is evaluated on the benchmark's own
  rule (newest wins) which 2610.09193 shows is the benchmark's actual construct.
