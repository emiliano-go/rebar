# 18 - Outcome-credited versioned prefix memory: pay for memory in answer value, not hit rate

**Claim.** Memory serving should allocate its KV/prefix budget by the *answer value
preserved*, not by cache hit rate, and should scope every restored prefix to a
(event, ingest, consumer) version. Three levers have each been measured positive
on Rebar, but never composed:

- version-scoped restore: **0 stale restores**, hit rate **50% vs 36.1%** at 6 MiB,
  p50 TTFT **1.44 ms vs 9.53 ms** (`super-decode` three-clock KV test);
- outcome-credited eviction: value preserved **.979 vs LRU .473** at 2000 pages,
  AUC .877 against the independent judge (`super-decode` outcome eviction);
- prefix restore is **1,991-5,363x cheaper** than the prefill it replaces, and a
  cache restore is a *prefill* lever, not a decode-speed lever
  (`super-decode/05`, prefix test).

The composition is a versioned prefix memory whose eviction policy maximizes
preserved answer value, with a commit-time validity check.

**Why this is not incremental.** It is not another cache with a better LRU. It
changes the objective (answer value, not hit rate), the key (a version triple, not
a prompt hash), and the audit (a restored prefix must be valid at consumer time).
The S6 stack showed that stacking *certificates* cancels their gains; this stacks
*one policy* with *one clock scope*, which is the opposite composition rule.

**Cross-domain inputs.**
- `super-decode` three-clock KV test: version tags on prefix pages; 0 stale
  restores; 50% hit at 6 MiB; TTFT 1.44 vs 9.53 ms.
- `super-decode` outcome-eviction: value-preserved pages .979 vs LRU .473; hit-max
  (LFU) .408; shortest-first .817; policies tie at 6000 pages.
- `super-decode/05`: prefix pages and decode KV share a pool; admission should
  reserve KV for the observed batch target, not maximize prefix hits.
- `super-decode/17` multirow serving: the real serving path measured **353 rows/s
  at 64 in-flight sessions**, 16x below the 5.59k kernel quote; multi-row is real
  (2-2.9x cheaper than row-at-a-time) but f16 does not compose at 64 rows (.76x).
- `super-memory/13`: pool recall is the LME bottleneck. More versioned context at
  the same latency is a pool-supply lever.
- `super-memory/09` IIMT: versioned interval records and taint, which supply the
  version key the cache needs.

**Novelty versus specific prior work.**

| Prior | What it does | What this adds |
|---|---|---|
| Three-clock KV test | tags prefix pages with version validity | no eviction by answer value |
| Outcome eviction | evicts by judged answer value | no version scoping, no prefix/KV pool split |
| Prefix admission | sizes KV vs prefix pages by two regimes | no outcome credit, no version key |
| IIMT (09) | interval-indexed memory with taint | storage index, not a serving cache |
| S6 stack | composes certificates end-to-end | shows certificate conjunction cancels; this composes one policy, not four |

**Mechanism.**

```
key    = (tenant, memory_version, consumer_scope)
page   = prefix snapshot of rendered memory context at that version
value  = expected answer preservation if this page is served
         (outcome-credited from offline judge labels, confidence-gated)
pool   = prefix pages + active-row KV (shared byte cap)
policy:
  admit page if marginal decode gain >= marginal prefill loss (n* rule)
  evict by lowest value / bytes, not LRU/LFU
  restore only if page.version is valid at consumer time; else re-derive
  audit every restore: stale=0, tainted=0
  f32 for rows >= 32 (f16 loses at 64 rows in multirow serving)
```

- Value is estimated per page from saved outcomes: a page is valuable if rows
  served from it were correct and would have been wrong without it. This is a
  counterfactual, so use the support-set proxy when re-answering is unavailable
  (as OCM did).
- Version validity is checked at restore and again at commit; a page that expires
  between restore and commit is re-derived or the answer is qualified.
- The pool split follows the two-regime rule: reserve KV for the observed batch
  target, give the rest to prefix pages.
- The metric is `value preserved / byte` and `MS recall at fixed p95 latency`,
  not hit rate.

**Expected effect.** Serving: p50 TTFT 1.44 vs 9.53 ms at 6 MiB, with .979 vs .473
value-preserved pages, so roughly 2x effective memory at the same byte cap. LME:
if the extra context adds the missing sessions for multi-session rows, MS recall
can rise; a +2 to +4 overall EM prediction is plausible but not measured. The
decode-side gain is prefill latency, not token throughput.

**Falsifiable predictions.**
1. At a 6 MiB cap, the versioned cache holds >=50% hit rate with 0 stale restores
   and 0 tainted restores on the saved multi-session trace; a plain LRU prefix
   cache holds <=36.1%.
2. Outcome-credited eviction preserves >=.9 of judged answer value at 2000 pages,
   while LRU preserves <=.5; at 6000 pages all policies tie (the pre-registered
   negative).
3. At fixed p95 end-to-end latency, MS judge rises by >=2 points versus the
   best-of {LRU, LFU, shortest-first} under the same byte cap. If the score is
   flat while TTFT falls, the candidate is a serving win only.
4. f16 pages at 64 rows lower throughput than f32 (measured .76x); the policy
   must use f32 for large row counts or cap rows at 16.
5. If version metadata is wrong, stale restores appear; the audit must catch at
   least one in a deliberately corrupted control.

**Test assignment.** Medium test: replay the existing multi-session serving trace
through the three policies (LRU, LFU, outcome-credited) with version tags and a
shared pool; measure hit rate, stale restores, value preserved, TTFT, and MS
judge at fixed latency. The components and traces exist; this is a composition
run, not a new model. Owner: a test agent that can run the Rust prefix bench and
the Python queue simulation.

**Risks.**
- Outcome value is estimated from a small judge sample and may overfit.
- Version metadata may be incomplete for older sessions.
- The pool split interacts with batch size; a bad `n*` can collapse throughput.
- Prefix hit gains may not translate to answer gains if the missing sessions are
  not the ones the reader needs.
- f16/multirow interactions can erase the throughput gain.

**Implementation sketch.** Extend the prefix-cache key with the version triple,
add an outcome-value table, and implement eviction by `value/bytes`. Reuse the
existing restore audit. Start as a simulation over the saved trace; no product
decoder changes.
