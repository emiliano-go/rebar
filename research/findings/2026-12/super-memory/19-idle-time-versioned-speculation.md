# 19 - Idle-time versioned speculation with outcome credit

**Claim.** Agent serving is bursty: a call arrives with a mostly reusable prefix,
then the session waits. The idle gap is free CPU. Prefill the *predicted* next
prefix during that gap, but only if the predicted prefix is version-valid at
consumer time and only if the pages are retained by answer value rather than hit
rate. This combines the measured idle-time speculation win (TTFT p50 3-6x lower
in simulation, throughput unchanged) with version-scoped restore (0 stale
restores, 50% vs 36.1% hit at 6 MiB) and outcome-credited eviction (.979 vs LRU
.473 value-preserved pages at 2000 pages).

**Why this is not incremental.** Prefix caching reuses what was already seen;
speculative decoding drafts *tokens* with a model. This speculates a *KV prefix*
from the agent's own structure during idle time, verifies it on arrival, scopes
it by a version triple, and prices retention by answer value. It is OS readahead
for memory pages, not a cache with a better LRU. It also composes *one policy*
(value) with *one clock scope* (version), the opposite of the S6 certificate
stack that cancelled itself.

**Cross-domain inputs.**
- `super-decode/20` idle-time prefix speculation: Premix traces have 59K median
  context but 1K new tokens (96.4% reusable); simulated TTFT p50 7.1 -> 1.2 ms
  at a=.9, p99 17.6 -> 11.6 ms, throughput identical (175.9 tok/s).
- `super-decode` three-clock KV test: 0 stale restores; 50% vs 36.1% hit rate at
  6 MiB; p50 TTFT 1.44 vs 9.53 ms.
- `super-decode` outcome eviction: value preserved .979 vs LRU .473 at 2000
  pages; AUC .877 against the independent judge; all policies tie at 6000 pages.
- `super-decode/05` prefix admission: prefix pages and active-row KV share a
  pool; reserve KV for the observed batch target.
- `super-decode/17` multirow serving: real serving path is 353 rows/s at 64
  sessions; f16 is .76x at 64 rows, so use f32 for large row counts.
- `super-memory/18` OCVPM: the version-keyed, value-evicted cache design.

**Mechanism.**

```
predictor: next_prefix = current_prompt + canonical_tool_result_template + schema
           (per session; accuracy a measured on traces)
idle gate: decode queue empty AND speculative pages < cap
prefill:    stream predicted prefix into pages tagged (hash, version, TTL)
arrival:    if hash matches AND version valid at consumer time:
              reuse pages; else drop (refcount) and prefill normally
retain:     evict by value/bytes, where value = judged answer preservation
            from offline outcomes (support-set proxy if re-answer unavailable)
audit:      every reused page records stale=0, tainted=0
rows:       f32 above 32 rows (f16 loses at 64)
```

**Expected effect.** TTFT p50 3-6x lower at prediction accuracy .6-.9 and <=20
req/s; p99 1.1-1.7x lower because queueing dominates the tail; throughput
unchanged while speculation is idle-only. Versioned value eviction roughly
doubles effective pages at a fixed byte cap, which raises hit rate under the
same memory. The LME effect is indirect: deeper memory context at the same
latency, so a +1 to +3 point MS gain is possible but unmeasured.

**Falsifiable predictions.**
1. At prediction accuracy >=.6, TTFT p50 falls >=3x at <=20 req/s with no
   throughput loss; at accuracy <=.3 it improves <1.5x (gate should disable).
2. Versioned speculation produces 0 stale and 0 tainted restores on the saved
   trace; a deliberately corrupted version control produces at least one, so the
   audit is not vacuous.
3. Value-based eviction preserves >=.9 of judged answer value at 2000 pages vs
   <=.5 for LRU; at 6000 pages the policies tie (pre-registered negative).
4. Speculation during a non-empty queue reduces throughput; the empty-queue gate
   is necessary.
5. At fixed p95 latency and byte cap, MS judge rises >=2 points over best-of
   {LRU, LFU, shortest-first}; if flat, it is a serving win only.

**Test assignment.** Medium: replay the saved multi-session trace through the
predictor and four policies, measuring TTFT p50/p99, hit rate, stale restores,
value preserved and MS judge at fixed p95. Components exist; this is a
composition run. Owner: a test agent with the Rust prefix bench and the Python
queue simulation.

**Risks.** Predictor accuracy on real traces is unknown; speculative pages can
thrash; value estimates overfit the small judge sample; version metadata may be
incomplete; f16/multirow interactions can erase throughput gains.
