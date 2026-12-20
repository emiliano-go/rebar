# 09 - Three-clock, validity-tagged prefix pages

**Second pass. Rank 3. Expected: p99 TTFT down; hit rate equal or better at lower capacity.**

## Claim
Prefix pages need the memory system's clocks and authority tags, not just a tenant and an LRU timestamp: event time (token position), ingest time (when the page was committed), consumer time (the query/deadline that will read it), plus version and authority scope. Eviction should follow consumer-clock reuse distance, and restore should be gated by version/authority admissibility.

## Cross-domain evidence
- `super-memory` TCEA (three clocks): every operator declares which clock it reads; aspect is lost even when timestamps survive.
- `super-memory` CAG (commit-time admissibility) and VSR (version-scoped retrieval with a leakage audit): the version is an explicit retrieval scope; later records may not leak into an answer about an earlier state.
- super-decode 05 (prefix admission) and its simulation: prefix capacity is worth 1.9-4.2x vs no cache, and over-reserving KV collapses throughput.
- Premix (2612.17776): 96.4% of prompt tokens are reusable in agent traces; the median call is 59K context with 1K new tokens.
- Mark Now, Sweep Later (2612.28038): LazySweep within 6.8% of optimum; masking drops hit rate 98% -> 54%; the first call after compaction loses 66% of hits.
- mzCache (2609.01338): restoration-oriented eviction under memory pressure, 2.1-5.5x TTFT.

## New conclusion
Hit-maximizing prefix caches are **authority-blind and clock-blind**: a page can be recent, frequently used, and inadmissible (wrong tenant, stale model/grammar version, superseded plan). The memory scan's gates apply unchanged to KV pages, but the cost function differs: a bad decode-page restore costs prefill and can leak state, while a bad memory retrieval costs an answer. The new method is to make page metadata a four-axis contract `{principal, version, event interval, consumer deadline}` and to measure the *hit loss* that authority gating causes - a number no current serving paper reports.

## Novelty vs prior work
Prefix-cache systems (LMCache, Premix, MarkNow) key pages by content/tenant and evict by recency or reuse distance; bitemporal memory work (DISCERN, REAL, TCEA) types clocks for records, not for KV pages. This is the first formulation that puts consumer time, version and authority on a KV page and treats the resulting hit loss as a measured quantity.

## Mechanism
Page record: `{tenant, checkpoint fingerprint, grammar/plan version, event interval, ingest time, last consumer time, authority scope, refcount}`. Restore checks all four axes. Eviction key: consumer-clock reuse distance (deadline-aware), not arrival LRU. Coverage ledger: pages excluded because inadmissible are counted separately from misses. Admit rows by deadline class (interactive vs background) and keep prefix capacity as the residual after block coverage (08).

## Expected effects
- Zero cross-version/cross-authority restores (a correctness property, not a speedup).
- Hit rate equal or higher at 10-20% lower capacity if stale pages are evicted early; hit loss from authority gating is the price, to be measured.
- p99 TTFT down for interactive rows under mixed load; mean throughput roughly flat.
- RSS: fewer resident pages at the same hit rate.

## Falsifiable predictions
1. Under a mixed deadline workload, consumer-clock eviction lowers p99 TTFT vs LRU at equal hit rate.
2. Authority gating rejects some high-frequency pages; the hit loss is measurable and <10% when tenants are stable, larger under tenant churn.
3. Version-tagged restore eliminates stale-prefix answers in a replay where an untagged cache produces at least one.
4. Reserving prefix capacity after block coverage beats reserving before it (ties to 08).

## Implementation sketch and risks
Extend the page manifest with version/authority/clock fields; a restore validator; a deadline-aware eviction heap; a ledger. Risks: metadata per page (bytes per page grow); tenant isolation is a product constraint; clock comparisons need a single time source; over-gating turns the cache off.
