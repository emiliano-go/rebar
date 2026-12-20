# 09 - Interval-indexed memory with taint: three clocks in one stabbing index

**Claim.** If memory really has three clocks (event, ingest, consumer) and aspect/
interval is a first-class field, then the natural index is not a vector store plus a
date filter. It is an interval index over three dimensions, with adjudication for
overlaps and taint for provenance. A query returns the *set of versions alive at a
consumer time*, not a top-k list. Revocation is intersection with the complement of a
tainted interval, not deletion.

**Cross-domain inputs.**
- `super-memory` first pass 01 (TCEA), 06 (VSR), C2 (three clocks), C8 (scoped
  authority): event/ingest/consumer time; aspect is lost even when timestamps survive
  (`2609.36457` Lapse: simple-present notes 0/128 flipped, progressive 36-68%).
- `novel-storage-systems` AFI: interval treap with stabbing, adjudication and taint;
  `research/prototypes/storage/afi` has 7 tests, and `research/proofs/storage/afi/Afi.lean`
  proves stab soundness/completeness, query optimality and taint amortization.
- `novel-storage-systems` CPQI: product-quantized certified search with a memory bound;
  useful when the payload index is approximate but the interval index must stay exact.
- `memory-organs/02` supersession lifecycle and `memory-organs/09` provenance-typed
  store invariants.
- `2611.15729` DISCERN bitemporal store; `2606.10694` REAL interval facts; `2607.27773`
  ChronoMem versioned snapshots; `2611.29004` consumer-time validity.

**Novelty versus the first pass and siblings.** TCEA (01) is a record schema and a
plan annotation, not an index. VSR (06) is snapshot retrieval, which materializes a
version and replays it. AFI is a storage index for versions, not a memory semantics:
it does not know about aspect, authority or consumer time. IIMT puts the three clocks
into one stabbing index and makes taint a first-class interval, so a revoked source
does not require deleting derived records. No sibling finding combines interval
indexing with memory validity *and* provenance taint.

**Mechanism.**

```
record = {
  payload, entity, attribute, value,
  event_iv   = [e0, e1),      # when the fact was true in the world
  ingest_iv  = [i0, i1),      # when this version was recorded / superseded
  taint_ivs  = [[t0,t1), ...],# propagated from revoked or poisoned sources
  aspect     = standing | ongoing | completed,
  authority, principal, source
}
```

- **Index.** An interval treap keyed by low endpoint with a max-high augmentation.
  Stabbing at `(clock, t)` returns all records whose interval on that clock contains
  `t` in `O(log n + k)`.
- **Adjudication.** When event intervals overlap and values conflict, compare
  authority, then ingest time, then consumer admissibility. Emit a resolution record
  `{winner, losers, reason, at}`; do not delete losers, because a historical query may
  need them.
- **Taint.** When source `s` is revoked at consumer time `r`, append `[r, inf)` to the
  taint set of every descendant in the provenance DAG. A record is admissible at `t`
  only if no taint interval contains `t`. Taint is monotone and never removed, which
  makes revocation auditable; a separate "cleared" record can re-admit a new version.
- **Three-clock query.** `current(T)`: stab `event_iv` and `ingest_iv` at `T`, filter
  by taint, adjudicate. `history(T1,T2)`: range stab and group by entity/attribute.
  `duration(T1,T2)`: clip event intervals to the window and sum, respecting aspect.
  `count_changes`: count adjudication boundaries, not raw records.
- **Aspect.** `ongoing` intervals stay open until an end event; `completed` close at
  their end; `standing` remain until superseded. A query at consumer time `T` uses
  `T` for "current" unless the question asks for a historical view, in which case the
  plan names an event-time `T`.

**Combinations.** IIMT is the storage substrate for TCEA and VSR: TCEA supplies the
clock semantics, VSR supplies the query-scoped snapshot, AFI supplies the exact
stabbing index and taint, and CPQI can index payloads for approximate semantic
candidates while the interval index filters exactly. JAME (11) can score the store
intrinsically because the index exposes versions and taint.

**Contradictions.**
- *Append-only verbatim substrate vs consolidation.* The memory-organs scan says keep
  raw evidence and rebuild indexes; IIMT keeps every version but adjudicates at read
  time, so it is append-only in storage and resolved in query. That is consistent, but
  it means storage grows without bound; a retention policy must be separate from
  revocation.
- *Recency vs authority.* CRT uses recency and trust as separate signals and finds
  precision/coverage trade-offs; IIMT's adjudication must not collapse them into one
  score. Keep the comparison lexicographic by authority, then currency, then
  relevance, and log the reason.
- *Taint vs usefulness.* Taint can remove a whole lineage when one source is revoked,
  including correct facts learned from it. The counterfactual is a re-derivation from
  an untainted source; if none exists, the answer must be qualified, not silently
  dropped.
- *Exact interval index vs fuzzy semantics.* Event boundaries are often unknown;
  an interval with an open end is not the same as a point. Represent unknown ends as
  `inf` with a confidence, and never let `inf` silently win a duration query.

**Expected LME effect.** Temporal and knowledge-update rows should gain most; multi-
session count/duration next; single-session recall should be neutral. A +2 to +5
overall EM prediction is plausible if the saved rows contain enough multi-version
overlap. If most rows have one version per fact, the gain is near zero, which is the
honest negative.

**Falsifiable predictions.**
1. At equal token budget, interval stabbing returns gold evidence at higher recall
   than flat top-k on temporal rows with overlapping versions.
2. On a synthetic revocation set, taint filtering reduces stale answers without
   reducing gold answers (because the untainted re-derivation remains).
3. On rows with a single version, IIMT ties a simple date filter. If it wins there,
   the implementation is leaking information.
4. Adjudication reason distribution predicts per-type error: authority conflicts
   should dominate knowledge update, currency conflicts should dominate temporal.

**Test assignment.** Cheapest test: a Python interval treap (or reuse AFI's Rust via a
small binary) over synthetic records plus 120 saved rows augmented with versions
reconstructed from supersession metadata. Metrics: stab latency, recall@budget,
outdated-retrieval rate, per-reason error. Pass: prediction 1 and 2 with bootstrap
intervals excluding zero, and prediction 3 not violated. Owner: a test agent that can
run Rust/Python, no model.

**Risks.** Interval endpoints are unknown or relative; taint over-approximates;
adjudication can be expensive if many versions overlap; saved rows may not carry the
metadata needed to reconstruct versions; a treap is harder to keep deterministic than
a sorted array.

**Implementation sketch.** Rust crate with `IntervalTreap<K,V>` (reuse AFI), a
`MemoryRecord` layer with three clocks and taint, an adjudicator with a lexicographic
policy, and query ops. Prototype in Python first for the semantics; port only the
index. No product code.
