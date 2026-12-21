# 31 - Methodology reset and the next high-upside mechanism: L2-sized shards with integer-dot decode

**Cycle 30. Methodology finding + one mechanism with a massive-gain prediction and kill criteria.**

## 1. Measured bottleneck, and why existing methods fail
- Serving packs <=1.29 rows/step at cap 64 (353 rows/s) while the 64-row kernel does 6,333 rows/s: the loop, not the kernel, is the bottleneck (22/23/24).
- Decode bytes are weights, not KV: weights dominate at serving batch (2611.23035); KV/prefix work is a prefill lever (05/07/09/13).
- The pool is 25.7% of parameters but ~56% of decode CPU in torch, and it is functional (elision KL 0.013-0.364, 15).
- Falsified as speed levers: speculation (acceptance 0.27-0.53; verify cost), dispatch fusion (handshake 0.05%), prefetch (no future band stream), grammar tree (7 rows cost 2.96x), per-band budgets (cost homogeneous), provenance FSM (no args gain), L2 residency alone (1.00x i8->f32), f16+multi-row (0.71x saturation).

## 2. Cross-domain search and the gap
Low-bit CPU kernel papers (RegLUT, FairyFuse, T-SAR, Vec-LUT, Litespark), SIMD memory-hierarchy work (2611.37426), and the local tests agree on one thing: the win is instruction count and data layout, not cache residency alone. The measured integer-dot kernel (2.05x at 128 rows) is the one kernel result that survived. The measured mixed-int8 budget (3.73 MB, KL 0.000775) fits the 4 MiB aggregate L2 of 8 cores. No test has yet combined: integer-dot instruction class + per-core L2-sized shards + pool-first row grouping.

**x86_64 cache caveat (added after review):** x86_64 caches are hardware-managed; software cannot guarantee that a write or loaded line remains resident in L2. `PREFETCH*`, `CLWB`/`CLFLUSH*`, and `taskset` do not pin data in L2; cache-partitioning features (where available) are coarse and still not a guarantee, and other threads/processes share the cache. "L2-sized" below therefore means the working set is *sized* to fit the per-core L2 capacity (<=376 KiB vs 512 KiB), not that residency is guaranteed. Residency is only an empirical hypothesis to test with `perf stat` L2 demand-miss/load counters; it was NOT measured in finding 32. Treat any residency claim as measured-only after those counters exist.

## 3. Mechanism
1. Represent weights as mixed int8: blocks int8 (5.95 MB) with `emb`/`head` f16, or the 3.73 MB budget pick (KL 0.000775).
2. Shard by output rows across 8 cores so each core's shard is <=376 KiB (fits 512 KiB L2); outputs are disjoint, so no all-reduce - one band-boundary sync.
3. Kernel: AVX2 integer dot (`vpmaddubsw` + `vpmaddwd`), activations quantized per row, 8-row register blocking.
4. Pool first: it is 56% of decode CPU. Sort batch rows expert-major so each expert's rows are contiguous, then run the same integer-dot shard kernel per expert, avoiding gather.

## 4. Massive-gain prediction (falsifiable, before testing)
- Decode >=2.5x over the f32 AVX2 baseline at 128 rows and >=1.5x end-to-end.
- Pool time <=20% of the step (from ~56%).
- L2 demand-miss rate for the shard <=10%.

**Kill criteria:** integer-dot <1.5x at 128 rows; shard L2 demand-miss >=20%; end-to-end <1.2x; any battery regression beyond the mixed-int8 KL budget.

## 5. Cheap probe first
Extend `prototypes/super-decode/rust-dispatch/src/bin/l2shard.rs` with an integer-dot + 8-row blocked variant (it already has the i8/f32 shard structure), measure rows/s at 16/64/128 and per-core L2 misses with `perf stat`. Only if the probe clears >=1.8x does the larger decoder test follow.

## 6. Why this is not incremental
It changes three things at once - weight representation, instruction class, and per-core working-set ownership - and it targets the measured hot spot (the pool) rather than the serving queue. It is the only direction where a measured kernel win (2.05x), a measured memory budget (3.73 MB < 4 MiB), and a measured hot spot (56%) all point the same way.

## Status separation
- Measured: integer-dot 2.05x; mixed-int8 KL 0.00056-0.00225; pool 56.1%; 3.73 MB budget.
- Modeled: the >=2.5x / >=1.5x e2e prediction.
- Open: the blocked integer-dot shard probe, L2 miss counters, the battery.
