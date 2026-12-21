# 16 - L2-resident int8 weight shards: 2.3x at one row, 1.2x at 128 rows

**Cycle 3. Promising representation strategy, not yet a breakthrough: the naive kernel is compute-bound.**

## Claim
Each core's f32 weight shard (1.54 MiB) exceeds its 512 KiB L2, so rows re-read weights from L3/DRAM. An int8 shard is 385 KiB and fits private L2. Tested in Rust with 8 threads, 3.08M weights, 128-wide rows: int8 shards give 2.34x at one row but only 1.23x at 128 rows because scalar i8-to-f32 conversion saturates the pipeline.

## Cross-domain evidence
- super-decode 01: row packing, 1.5-4.7x measured, compute-bound after packing.
- per-band-budgets test: global f16 weights 3.0x (512) / 3.5x (2048) decode at 0.89-0.91x prefill.
- measured-structure: int8 blocks KL 0.00353; best mixed budget 0.000775 at 3.73 MB, which is under the 4 MiB aggregate L2 of 8 cores.
- GPUFreeLinScaleLLM (2611.37426): L2 prefetch timeliness is the multicore bottleneck before DRAM bandwidth.
- RegLUT/FairyFuse: register blocking and fused GEMV are how low-bit CPU kernels win.

## Novelty vs prior work
Low-bit CPU kernels optimize the inner loop for one token. This sizes each core's weight shard to *private* L2 and keeps it hot across many rows and sessions, which is a capacity/layout decision rather than an instruction-selection one. It is also different from f16 storage, which halves bytes but still leaves each shard above L2.

## Mechanism and prototype
`prototypes/super-decode/rust-dispatch/src/bin/l2shard.rs`: n_out=24064, n_in=128, 8 threads each owning n_out/8 output rows, sweep R activation rows, accumulate. Compare i8 shard (385 KiB) with f32 shard (1.54 MiB).

| rows | f32 shard ms | int8 shard ms | ratio |
|---|---|---|---|
| 1 | 0.96 | 0.41 | 2.34x |
| 8 | 2.17 | 2.24 | 0.97x |
| 32 | 10.25 | 8.54 | 1.20x |
| 128 | 41.95 | 34.22 | 1.23x |

## New conclusion
L2 residency alone does not move the row-scaling curve: once rows amortize the weight read, the scalar int8 kernel is limited by conversion and multiply throughput, not by bytes. The representation only pays if the kernel is vectorized (AVX2 i8 load, widen, FMA) and register-blocked over rows. The measured 3.73 MB mixed-int8 budget fitting aggregate L2 is the real opportunity, and it needs the kernel first.

## Expected effects
- Vectorized int8 shard: 2-3x over f32 at large rows if bandwidth-bound; quality from the measured KL budget.
- RSS: weights 3.7 MB vs 12.3 MB f32.

## Falsifiable predictions
1. With an AVX2 i8->f32 kernel, the int8 shard stays >=2x at 128 rows (the scalar version falls to 1.23x).
2. Per-core L2 demand-miss rate falls below 10% for the int8 shard and stays above 30% for f32.
3. Mixed int8 with f16 embedding/head keeps KL < 0.001 at 3.7 MB.

## Implementation sketch and risks
AVX2 conversion + FMA, 8-row register blocking inside each shard, a band-boundary sync only. Risks: int8 quality on `emb.weight` (keep it f16), conversion cost, and code complexity versus the measured f16 win.
