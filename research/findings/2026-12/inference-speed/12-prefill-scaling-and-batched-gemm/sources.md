# Sources

## 2611.07105 - NUMA-Torch (2026-11-04)
https://arxiv.org/abs/2611.07105
- "prefill throughput on multi-socket CPUs is often limited by sustainable DRAM bandwidth rather than peak floating-point throughput."
- "prefill speedups of up to 2.63x on a dual-socket Haswell platform, up to 1.87x on a dual-socket Cascade Lake platform."

## 2612.10178 - Prefill Does Not Need the Full FFN (2026-12-07)
https://arxiv.org/abs/2612.10178
- "substantial FFN capacity (37.5% to 50% on the evaluated models) can be removed during prefill ... while keeping the full FFN in decode."

## 2610.39216 - PDScope (2026-10-29)
https://arxiv.org/abs/2610.39216
- "2.5-10.3x higher prefill throughput and 2.1-6.1x higher decode throughput than existing systems."

## 2610.28671 - SubTernary (2026-10-17)
https://arxiv.org/abs/2610.28671
- "unified graph caching (+1.23x stepwise)."

## 2609.38386 - Decode-Latency Feedback Prefill (2026-09-29)
https://arxiv.org/abs/2609.38386
- "reduce P99 inter-token latency by 24.8%, 30.1%, and 28.2% ... mean P99 time to first token increases 34.8%."

## Rebar internal measurements (2026-12-19)
- Prefill tok/s medians at 512/2048/8192 bytes: 1 thread 6,969/6,777/6,687; 4 threads 14,833/14,148/11,752; 8 threads 16,569/16,704/15,309.
- Implied 8-thread throughput ~102 GFLOP/s at 512-2048 bytes, against a ~576 GFLOP/s AVX2 FMA peak estimate (8 cores x 4.5 GHz x 16 FLOP/cycle).
