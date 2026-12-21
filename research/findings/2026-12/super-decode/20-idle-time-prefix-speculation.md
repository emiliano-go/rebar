# 20 - Idle-time prefix speculation: prefill the next prefix while the CPU is idle

**Cycle 5. Rank 1 of this cycle. Expected TTFT p50 3-6x lower at unchanged throughput; p99 1.1-1.7x lower.**

## Claim
Agent serving is bursty: a call arrives, the prefix is mostly reusable, then the session thinks or waits. The idle gap before the next call is free CPU. Speculatively prefill the *predicted* next prefix (system prompt + tool schema + prior turns + template) during that gap, verify on arrival, and reuse the KV if it matches. Wrong predictions cost only idle cycles and evictable pages, not throughput.

## Cross-domain evidence
- Premix (2612.17776): agent traces have a median 59K context but only 1K new tokens; 96.4% of prompt tokens are reusable.
- Mark Now, Sweep Later (2612.28038): pricing retained context beats eager sweeping; compaction loses 66% of hits on the first call.
- Prefix-Cache Thrashing (2612.29390): hit rate is a stability property under burst; admission must be per replica.
- multirow-serving test: real serving p99 is 1.29 s at cap 64, dominated by per-request work and prefill, not by the decode kernel.
- Write, Return, Reserve (2612.02487): extra concurrency helps only below CPU saturation - so idle-time work is the right place to spend.

## Novelty vs prior work
Prefix caching reuses prefixes that were already seen; speculative decoding drafts *tokens* with a model. This speculates a *KV prefix* during idle time from the agent's own structure (plan, schema, prior turns), and verifies it at arrival. It is closer to OS readahead than to either: the unit is a page of KV, the predictor is the workload, and the cost is idle capacity.

## Mechanism
A per-session predictor proposes the next prefix (previous prompt + canonical tool result template + schema). While the decode queue is empty, the prefiller streams that prefix into KV pages tagged with the prediction's hash and a short TTL. On arrival, compare the actual prefix; on a match, skip those pages of prefill; on a miss, drop the pages (refcount) and prefill normally. Gate: only when the queue is empty and resident speculative pages are below a cap that leaves room for the decode batch.

## Prototype (`prototypes/super-decode/idle-prefill/idle_prefill_sim.py`)
Measured/reported costs: prefill 0.0483 ms/token, decode T(n) from the measured curve. Poisson sessions, prompt 24-256 bytes, predictable fraction q=0.85, prediction accuracy a, idle-only speculation.

| load | policy | TTFT p50 | TTFT p99 | hit rate | wasted prefill |
|---|---|---|---|---|---|
| 10 req/s | no spec | 7.1 ms | 17.6 ms | - | 0 |
| 10 req/s | spec, a=0.6 | 1.7 ms | 12.4 ms | 0.62 | 1,148 ms |
| 10 req/s | spec, a=0.9 | 1.2 ms | 11.6 ms | 0.90 | 300 ms |
| 20 req/s | no spec | 7.2 ms | 20.1 ms | - | 0 |
| 20 req/s | spec, a=0.6 | 2.1 ms | 16.8 ms | 0.61 | 2,014 ms |
| 20 req/s | spec, a=0.9 | 1.3 ms | 14.8 ms | 0.90 | 581 ms |

Throughput is identical in every row (175.9 / 339.5 tokens/s): the speculative work is taken from idle time.

## Expected effects
- TTFT p50 3-6x lower at 0.6-0.9 prediction accuracy; p99 1.1-1.7x lower because queueing dominates the tail.
- Throughput unchanged at low/moderate load; the gate must switch speculation off when the queue is non-empty.
- RSS: speculative KV pages, capped; wasted pages are evicted on miss.
- The benefit is largest exactly where 18's p99 is worst: prefill-heavy bursts.

## Falsifiable predictions
1. With prediction accuracy >=0.6, TTFT p50 falls >=3x at <=20 req/s with no throughput loss.
2. At accuracy <=0.3, the wasted prefill exceeds the saved prefill and TTFT p50 improves <1.5x - the gate should disable it.
3. p99 improves less than p50 (queueing dominates), so a p99 claim must come from admission, not speculation.
4. Speculation during a non-empty queue steals decode rows and *reduces* throughput; the queue-empty gate is necessary.
5. The predictor's hit rate measured on real agent traces is the single parameter that decides the win.

## Implementation sketch and risks
A prefix predictor per session, a speculative prefill queue with TTL and a page cap, hash verification on arrival, and a gate on queue emptiness. Risks: memory held by wrong predictions, thrash with short TTLs, predictor accuracy unknown on real traces, and correctness of the KV hash/version check (finding 09's validity tags apply).

## Update after cycle 6

Finding 21 measured the predictor on 400 real BFCL queries: the incremental user bytes are only ~15% predictable (oracle nearest neighbour), so q=0.85 holds only for append-only sessions whose history is already cached. The mechanism's marginal value is therefore concentrated in **cold resumes** (prefix evicted), not in ordinary calls. The simulation in this finding remains valid for q=0.85; the gate is the measured reuse-vs-residency, not accuracy alone.

## Final status: tested and dropped (cycle 42)

On 1,707 DSH sessions and 314,617 calls, next-prefix reuse is 98.03% aggregate (p50 99.86%): q=0.85 does hold for append-only multi-turn sessions, unlike the 2.9% on single-turn BFCL queries. But idle speculation is not a lever: a 16 MB speculative cache saves 2.2 KB per call (1.9% of prefill) with 45% wasted prefill, and 64 MB+ saves <=56 B per call. Plain prefix caching dominates: 16 MB residency gives 95.8% hits (cold 20.4%) with 3.12 evictions/call and 113 KB re-prefill; 64 MB+ gives 99.4% (cold 19.0%), 0.08-0.18 evictions and 16.9 KB. The queue is empty 62.7% of the time, but benefit and eviction risk are anti-correlated. Decision: **drop speculative prefill, keep plain prefix caching**. No decoder prototype was run; these are TTFT proxies.
