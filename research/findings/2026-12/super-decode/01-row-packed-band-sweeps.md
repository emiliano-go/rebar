# 01 - Row-packed band sweeps: one weight pass for sessions and verify tokens

**Rank 1. Expected: 1.5-4.7x measured at 128 rows on a shared host; 3.25x modeled compute floor; no RSS change.**

## Claim
The unit of decode work should be a *band sweep over all rows*, not a token over all bands. Every row that needs the same band (other sessions, and the K verify tokens of a speculative step) is packed into the same weight stream and accumulated in 8-row AVX2 registers.

## Cross-paper evidence
- RegLUT (2612.08817): batched ternary inference is *not* memory bound at edge batch sizes; matmul is 71-97% of prefill, so the inner loop, not bytes, is the gap. Register blocking gives 1.69x over Vec-LUT and 2.97x over llama.cpp ternary, bit-exact.
- FairyFuse (2604.20913): the fused 8-GEMV widely-linear kernel moves a memory-bound GEMV toward the CPU's compute ridge; the same compression is negligible on bandwidth-rich GPUs. 32.4 tok/s on one Xeon socket, near-lossless.
- Ternix (2611.36480): dependency-aware parallel scheduling of table-lookup work is what makes ternary CPU decode fast.
- Gemma 4 K=V (2611.23035): weights are ~85% of the bytes a decode step reads at serving batch sizes, so KV savings barely move step time. The converse is the point here: weight re-reads per row are the cost.
- MemVanta (2611.27997): cutting RSS 47.5% cost 5x generation throughput; memory savings are not speed.
- GPUFreeLinScaleLLM (2611.37426): with SIMD MVM, L2 prefetch timeliness is the multicore bottleneck before bandwidth is.

## Novelty vs prior work
RegLUT/FairyFuse block registers *within one token's* GEMV. The repo's `Job::Matmat`/`par_rows` and 8-row AVX2 matvec already batch rows of one kernel. This finding makes row packing the *scheduling invariant across* (a) sessions and (b) speculative verify tokens, and pairs it with the band-resident weight stream, so the pass count is `ceil(rows/8)` per band rather than `rows` per band. None of the scanned papers combines cross-session row packing with multi-token verify packing as one weight-reuse budget.

## Mechanism
For band b: load its weight tile once, keep 8 activation rows in YMM accumulators, stream the tile. Rows come from a per-band row list filled by the scheduler (one entry per active session, plus K entries per session when verifying). Weights stay in L2/L3 across the 8-row block; activation rows are contiguous after a per-band transpose.

## Expected effects
- Local prototype (12.6 MB band, 128 rows, one core): per-row 261.2 ms vs block8 56.0 ms = **4.66x** in the quietest run, exact parity; repeated runs on a loaded shared host gave 1.5-3.4x (medians: per-row 617 ms, block8 414 ms, AVX2 block8 183 ms). Files: `rowblock-local.jsonl`, `rowblock-repeat.jsonl`.
- Cost model: compute floor is 7.0 ms at 35% AVX2-FMA peak vs 22.9 ms today, i.e. **3.25x**; the bandwidth projection alone would be 8x, so the kernel becomes compute-bound.
- CPU: same FLOPs, ~8x fewer weight loads per row; RSS unchanged (weights already resident).
- Continuous batching saturates at 6.9-13.1k rows/s depending on the fixed per-step cost, vs 5.59k today.

## Falsifiable predictions
1. A block8 matmat over 128 rows is >=1.5x faster than per-row matvec on the same weights under load, and block16 is *not* reliably faster than block8 (register pressure). Prototype range: 1.5-4.7x.
2. Perf counters show L1/L2 weight-load misses per row falling by ~8x; time moves from a bandwidth plateau to an IPC plateau.
3. After packing, f16 weights give <10% more (compute-bound), so the existing f16 win does not stack.
4. Speedup is flat in batch beyond 8 rows per band (only the tail block is underfilled).

## Implementation sketch and risks
Band-major outer loop, per-band row list, transposed activation buffer, 8-row AVX2 accumulator with a scalar tail. Risks: the transpose costs a pass over activations (small vs weights); reassociation changes logits, so gate on the battery and the smallest decision margin (finding 13 of `inference-speed`); register pressure makes 16 rows slower; row list construction must not add a dispatch per row (claim tiles, not rows).
