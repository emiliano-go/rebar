# Inference speed on CPU: scanning December 2026

Fourteen synthesized findings from a 12-month arXiv scan (submitted 2025-11-01 to 2026-12-31, priority 2026-09..12), filtered for what can move Rebar's 3.08M byte-level decoder. Each folder has `README.md` (claim, cross-paper evidence, Rebar applicability, risk), `sources.md` (IDs, titles, dates, URLs, quotes, numbers) and `experiments.md` (test plan plus a CPU experiment where one could be run). `papers-read.md` records what was read and how deeply.

## Ranked opportunities

| Rank | Finding | Expected speedup | Effort | Risk | Evidence strength |
|---|---|---|---|---|---|
| 1 | [01 Weight precision and bandwidth](01-decode-bandwidth-and-weight-precision/README.md) | decode 1.25-1.5x (f16, measured); int8 1.5-2.2x potential | Low-Med | Med (quality) | Strong |
| 2 | [03 Thread pool, spin and SMT](03-thread-pool-spin-smt/README.md) | decode 1.1-1.25x by using 8 threads, spin 10k | Very low | Low | Strong (local) |
| 3 | [02 Batching and prefill/decode interference](02-batching-and-prefill-decode-interference/README.md) | serving throughput 2-5x at batch 8-32 | Med | Med (latency) | Strong |
| 4 | [12 Prefill scaling and batched GEMM](12-prefill-scaling-and-batched-gemm/README.md) | prefill 1.5-2.5x if 8-thread scaling improves | High | Med (correctness) | Medium |
| 5 | [04 L3 residency, layout and prefetch](04-l3-residency-layout-prefetch/README.md) | 1.05-1.2x | Med | Low-Med | Medium |
| 6 | [05 SIMD register blocking and fusion](05-simd-register-blocking-fusion/README.md) | attention kernel 1.57x; 1.05-1.15x e2e | Med | Med (parity) | Medium |
| 7 | [08 KV cache, prefix caching and paging](08-kv-cache-prefix-paging/README.md) | prefix restore 69-129x; capacity 2-4x; decode 1.0-1.1x | Low-Med | Med | Strong |
| 8 | [11 Tiny-model fixed costs](11-tiny-model-fixed-costs/README.md) | cold start up to 2x; ms-scale wins | Low | Low | Medium |
| 9 | [06 Low-bit CPU kernels](06-low-bit-cpu-kernels/README.md) | decode 1.2-1.8x only if int8 passes | High | High (quality) | Medium |
| 10 | [09 Sparsity and early exit](09-sparsity-early-exit/README.md) | prefill 1.15-1.35x; decode ~1.0x or worse | Med-High | High | Medium |
| 11 | [07 Speculative decoding on CPU](07-speculative-decoding-cpu/README.md) | 0.43-0.52x measured today | High | High | Strong (negative) |

## Cross-cutting gates (apply to every item above)

- [13 Quantization quality gating](13-quantization-quality-gating/README.md): a precision change is a behavior change. Gate on the battery plus the smallest decision margin, never on perplexity alone.
- [14 Measurement methodology](14-measurement-methodology/README.md): warm, phase-separated, pinned, repeated, with spread. At 8 threads the measured noise floor is ~10% on decode.

## Not feasible this cycle

- [10 Architecture-level levers](10-architecture-level-levers/README.md): MoE, linear attention and hybrids need a new checkpoint and training. Ranked last despite strong published wins.

## What recurs across the papers

1. **Decode is a bytes problem.** Every decode win in the corpus is either fewer bytes (ternary/LUT, KV sharing, f16, denser layouts) or the same bytes amortized over more tokens (batching, prefix reuse, speculation). None is a pure FLOP reduction.
2. **Prefill and decode want opposite systems.** Prefill is compute-bound and parallel; decode is bandwidth- and latency-bound. PDScope, ConServe, NUMA-Torch and the mobile NPU studies all win by treating them separately. Rebar's f16 result is the same asymmetry: it helps decode 1.25-1.52x and hurts prefill up to 0.41x.
3. **Kernel wins need serving support.** vSkipper skipped 8 of 32 layers and decoded 14.6-21.0% slower until the loop was routing-aware; SubTernary's systems work was 35% of its gain against 6% for the ternary kernel.
4. **Constants dominate at small scale.** Parameter count explains 15-40% of latency variance in the mobile studies, and framework/thread/frequency choices move energy by 40-50%. A 3M model is the extreme end of that regime.
5. **Memory savings are not speed.** MemVanta cut RSS 47.5% and lost an order of magnitude of throughput; f16 prefill is the local version of the same trap.

## Where the papers disagree, and why

- **Speculative decoding:** SubTernary 3.99x, Cassandra 2.41x and Lever 2.93x versus RegLUT's 0.41-0.62x and Rebar's 0.43-0.52x. The difference is draft cost and acceptance, plus verify chunk size: speculation wins when the draft is much cheaper than the target and the verifier batches enough tokens.
- **Batching:** throughput always rises with batch, but Nightjar shows speculation flips from helpful at low load to harmful at high load, and prefix-cache thrashing shows unbounded concurrency can make latency 20-35x worse.
- **NUMA/affinity:** NUMA-Torch gets 1.87-2.63x on multi-socket machines, yet single-socket pinning was slower than default in 143/144 configurations. Locality only pays when it does not sacrifice aggregate bandwidth.
- **Layer skipping:** FLOPs fall, but latency can rise at batch 1 and the benefit shrinks at batch 8 as batches traverse the union of layers.

## Hardware assumptions to translate

Rebar's host is a single-socket Zen3: 8 cores/16 threads, 32 MiB L3, AVX2+FMA, **no AVX-512 and no int8 VNNI**, dual-channel DDR4. Many headline results assume AVX-512 (FairyFuse), AMX/i8mm (RegLUT's dot path), HBM/PCIe (KV and serving papers), multi-socket NUMA (NUMA-Torch) or mobile NPUs. The mechanisms transfer; the absolute numbers do not. The closest analogues are the edge-CPU papers (M1, Orin, i7, Snapdragon), which is why they carry weight here.

## Five experiments to run next

| # | Experiment | Command sketch | Expected | Risk |
|---|---|---|---|---|
| 1 | Pin 8 physical cores, spin 10k | `RB_THREADS=8 RB_POOL_SPIN=10000 taskset -c 0-7 bench ... 2048 128` | decode 1.04-1.25x | power while idle |
| 2 | f16 decode-only phase split | add a harness flag; run battery + bench | decode 1.25-1.5x, prefill unchanged | quality gate |
| 3 | Batch sweep at 128/2048 window | `decode_many` script, batch 1..32 | throughput 2-5x | per-request latency |
| 4 | Prefill tile/barrier sweep | standalone tile-size variant, then parity gate | prefill 1.5-2x | correctness |
| 5 | Prefix-cache admission cap under burst | replay 4x steady sessions with a cap | avoids 20x latency collapse | throughput tradeoff |

**Do this first (2 minutes):** run experiment 1; it needs no code change and decides whether the current "8-12 threads" guidance is costing decode throughput.
