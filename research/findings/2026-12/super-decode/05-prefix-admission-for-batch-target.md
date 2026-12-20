# 05 - Prefix-page admission sized to the decode batch target

**Rank 5. Expected: 1.9-4.2x over no prefix cache; avoid a 4x collapse from over-reserving KV.**

## Claim
Prefix memory and decode-row KV come from one pool. Admission should reserve KV for the *observed* batch target and give the rest to prefix pages - not maximize prefix hits, and not reserve a fixed large KV cap. Tenant caps are a measurable tax at small capacity.

## Cross-paper evidence
- Premix (2612.17776): 2.8-7.1x throughput, 1.9-2.0x lower mean TTFT vs SOTA; in agent traces the median call is 59K context with 1K new tokens and 96.4% of prompt tokens are reusable.
- Prefix-Cache Thrashing (2612.29390): above cache-disabled throughput, steady-state service requires high KV hit rates; a load-aware escape route cascaded a 400-session surge to 4/4 replicas, while per-replica caps kept hits cluster-wide.
- Mark Now, Sweep Later (2612.28038): LazySweep is within 6.8% of the offline optimum; masking cuts cost to 0.50x but drops hit rate 98.2% -> 53.7%; the first call after compaction loses 66% of hits.
- Write, Return, Reserve (2612.02487): returning unused KV raises concurrency, but throughput rises only 1.17-1.26x below CPU saturation and not at all above it; at 16k context, 99.4% of the cache is never written during a ~100-token generation.
- Gemma 4 K=V (2611.23035): weights are ~85% of decode bytes, so KV capacity is an admission lever, not a decode-speed lever.
- Local simulation (`prototypes/super-decode/prefix-admission`): prefix caching 527/1013/1151 tok/s at 2000/3000/6000 pages vs 275 tok/s no-cache; tenant caps cost 11% at 2000 pages; reserving KV for 64 rows when memory is 2000 pages collapses to no-cache throughput.

## Novelty vs prior work
Premix, Thrashing and MarkNow optimize KV-hit rate for GPU serving where prefill and decode share the device. Here the decoder is 3M parameters: weights fit L3 and dominate decode bytes, so the objective is rows per step, and prefix pages only buy prefill. The policy is therefore a two-regime rule keyed on whether decode or prefill dominates the step, with a per-tenant cap that is only worth paying when capacity is ample.

## Mechanism
Track per-tenant prefix pages, active rows and prefill time saved. Compute `n*` = rows where marginal decode throughput gain equals marginal prefill loss. Reserve `n* x KV_pages_per_row`; evict prefix pages by reuse distance beyond that. Recompute every few seconds from measured step time.

## Expected effects
- 1.9-4.2x tokens/s vs no cache in the simulated multi-tenant workload.
- Over-reserving KV: up to 4x throughput loss (collapse to no-cache) under tight memory.
- Tenant caps: about -11% hit rate and -11% throughput at 2000 pages, ~0 at 6000.
- RSS: prefix pages are the variable; the cap is the knob.

## Falsifiable predictions
1. At fixed CPU, raising KV concurrency beyond the saturation row count does not raise throughput (matches 2612.02487).
2. Prefix-capacity gains are visible in TTFT/prefill time, not in decode step time.
3. A tenant cap costs hit rate only when total capacity is within ~2x of the working set.
4. A fixed 64-row KV reservation is worse than a measured 24-row target on tight memory.

## Implementation sketch and risks
Per-tenant page accounting, reuse-distance eviction, a periodic `n*` estimate from step timing. Risks: tenant isolation is a product constraint (existing namespacing/refcounts must be preserved); eviction metadata cost; oscillation if `n*` is recomputed too often.
