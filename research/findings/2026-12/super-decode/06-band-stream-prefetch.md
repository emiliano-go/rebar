# 06 - Band-stream prefetch with decoupled distance and degree

**Rank 6. Expected: 3-8% decode if L2 demand-miss rate is currently >5%.**

## Claim
The band's weight stream is sequential and known one band ahead. Decouple prefetch lookahead from prefetch degree (deep lookahead, low degree) and prefetch the next band's weights while the current band computes; keep KV/attention metadata on a separate pass so it does not pollute the weight stream.

## Cross-paper evidence
- GPUFreeLinScaleLLM (2611.37426): SIMD MVM exposes L2 prefetch timeliness as the multicore bottleneck; private L2 + 12-cache-line lookahead at degree 1 reaches 3.2-3.4% demand-miss rate up to 16 cores, then bandwidth dominates. AVX-512 is within 1.2% of AVX2, so the win is prefetch, not ISA width.
- T-SAR (2511.13676) and Vec-LUT (2512.06443): low-bit CPU inference is dominated by table/weight memory requests, and bandwidth is only ~40% utilized because accesses are non-contiguous.
- CXL-SSD KV (2609.26828): block-I/O threads sharing LLC with inference threads; isolating their cache lowers P99 TTFT up to 44%.
- NUMA-Torch (2611.07105) and autonuma_ext (2612.28865): locality only pays when it does not sacrifice aggregate bandwidth; single-socket pinning was often slower than default.

## Novelty vs prior work
The repo already streams bands and has an 8-row AVX2 matvec. This is a specific micro-optimization: a software prefetch schedule for the *next band* with distance/degree tuned separately, plus cache isolation for non-compute threads. Prior work tunes prefetch on GPU-adjacent SIMD multicore models; none targets a 3M-parameter band ring with a persistent worker pool.

## Mechanism
`_mm_prefetch(T0)` the next band's tile lines at distance 12, degree 1, issued by the worker that owns the row block; keep KV ring reads on a non-temporal or separate pass; pin cache-management threads away from the decode cores.

## Expected effects
- L2 demand-miss rate to ~3% (from an unknown baseline; measure first).
- +3-8% decode if misses were >5%; ~0 if already <3%.
- CPU: a few extra instructions per cache line; RSS unchanged.

## Falsifiable predictions
1. `perf stat` shows L2 demand-miss rate; if it is already <3%, prefetch changes decode by <1%.
2. Distance 12/degree 1 beats distance 12/degree 4 and distance 4/degree 1 on this access stream.
3. Isolating cache-management threads improves P99, not mean.

## Implementation sketch and risks
Prefetch intrinsic in the band loop behind a flag; measure with `perf stat -e L1-dcache-load-misses,LLC-load-misses`. Risks: prefetching the wrong band (row order changes), cache pollution, and no gain when the working set already fits L2.
