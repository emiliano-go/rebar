# Prefill scales only 2.4x on 8 cores and plateaus near 100 GFLOP/s

**Claim.** Prefill is the compute-bound phase and should scale with cores, but Rebar reaches about 2.4x from 1 to 8 threads and a flat ~100 GFLOP/s across prompt lengths 512-8192. That is roughly a sixth of the AVX2 FMA peak of this 8-core part, so the limit is not available work. The likely constraints are small GEMM shapes, per-tile synchronization, and the f16 path being unusable for batched prefill. This is the largest single headroom in the scan.

**Cross-paper evidence.**
- NUMA-Torch (2611.07105): prefill on multi-socket CPUs is "often limited by sustainable DRAM bandwidth rather than peak floating-point throughput", and affinity-aware placement yields 1.87-2.63x prefill speedups. On a single socket, pinning all work to one socket was worse than default in 143/144 configurations, a reminder that "more local" is not always faster.
- SlimPrefill (2612.10178): 37.5-50% of FFN capacity can be removed during prefill while keeping full FFN in decode, so prefill has redundant compute to give.
- PDScope (2610.39216): phase-aware scheduling yields 2.5-10.3x higher prefill throughput, because prefill wants aggressive loading while decode wants conservative transfer.
- SubTernary (2610.28671): unified graph caching alone is 1.23x on CPU, evidence that launch and graph overhead is a first-order prefill cost at small sizes.
- Decode-Latency Feedback Prefill (2609.38386): chunking prefill to protect decodes cuts P99 inter-token latency 27.7% but raises P99 TTFT 34.8%, the explicit tradeoff of prefill scheduling.

**Rebar applicability.** Direct. On host A (bench, 5 reps, medians) prefill throughput is:

| prompt bytes | 1 thread | 4 threads | 8 threads |
|---|---|---|---|
| 512 | 6,969 tok/s (42.9 GF/s) | 14,833 (91.4) | 16,569 (102.1) |
| 2,048 | 6,777 (41.7) | 14,148 (87.2) | 16,704 (102.9) |
| 8,192 | 6,687 (41.2) | 11,752 (72.4) | 15,309 (94.3) |

GFLOP/s assumes 3.08M parameters and 2 FLOPs per parameter per token, so it is a lower bound (attention adds work). The 8-thread number is 2.4x the 1-thread number, not 8x; the 8192 drop at 4 threads is consistent with KV outgrowing L3. For comparison, f16 weights make prefill worse, not better (5,315 vs 12,825 tok/s at 8 threads), so the f16 path is decode-only in its current form.

**Risk.** (1) Prefill and decode share cores; making prefill faster can make decode latency worse. (2) The GFLOP/s estimate could be off if the model executes extra structure, so treat the utilization fraction as an order of magnitude. (3) Tile-size and barrier changes risk correctness, and Rebar's prefill parity is gated exactly against the banded step loop.
