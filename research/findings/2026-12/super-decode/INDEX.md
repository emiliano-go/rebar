# Super-decode: cross-research synthesis for Rebar's CPU decoder

Scope: decoding/inference/serving/parallelism/batching/speculation/KV/quantization/scheduling/CPU-kernel/attention/structured-decoding literature, cross-read against Rebar's 3.08M byte-level model, Rust decoder and current serving numbers (decode 22.9 ms / 5.59k tok/s, prefill 49.5 ms / 20.7k tok/s, barrier-bound past 4 threads, ~48 dispatches/token, multi-session memory-bound, LME EM .2617/F1 .3497, BFCL ~28%).

Protocol: **51 arXiv API queries -> 1,917 unique papers** recorded in `papers-read.md` (1,156 submitted 2025-12..2026-12, rest foundational); all at abstract level; **36 read in full text** (digests in `data/digests/`, notes in `data/deep-notes.md`). Web search was not needed for discovery; the arXiv API was rate-limited, which is why the scan used long backoff.

## Ranked candidates

| Rank | Finding | Expected decode effect | Effort | Risk | Evidence |
|---|---|---|---|---|---|
| 1 | [01 Row-packed band sweeps](01-row-packed-band-sweeps.md) | **2.3-4.7x** at 128 rows | Med | Med (parity, layout) | Strong (local prototype 4.66x + 4 papers) |
| 2 | [04 Branch-tree grammar verify](04-branch-tree-grammar-verify.md) | **1.3-2.0x** on structured spans | Med-High | Med (rollback) | Medium (GaaD 2.7x on forced runs) |
| 3 | [03 Regime-gated speculation](03-regime-gated-speculation.md) | **1.5-2.4x** bandwidth-bound; <1x after 01 | Med | High (acceptance) | Strong (mixed signs, model) |
| 4 | [02 Dispatch fusion and straggler tiles](02-dispatch-fusion-and-stragglers.md) | 0-1% handshake; **5-15%** if straggler-bound | Low-Med | Low | Strong (local Rust bench) |
| 5 | [05 Prefix admission for the batch target](05-prefix-admission-for-batch-target.md) | **1.9-4.2x** vs no cache; avoid 4x collapse | Med | Med (isolation) | Strong (sim + 5 papers) |
| 6 | [06 Band-stream prefetch](06-band-stream-prefetch.md) | **3-8%** if L2 miss >5% | Low | Low | Medium |
| - | [07 Negative: KV compression, layer skipping, RSS](07-negative-not-decode-levers.md) | <=1.0x | - | - | Strong (negative) |

## New conclusions (not in the repo's existing speed-max notes)

1. **Decode is weight-traffic-per-row bound, so the lever is rows per sweep, not bytes per weight.** Row packing gave 4.66x in the local prototype; f16's projection is 2x. Prefer rows over precision.
2. **Row packing and speculation are substitutes, not multipliers.** Both amortize weight traffic. After 8-row packing the step is compute-bound, so the same speculative config that projects 1.7x before packing projects ~0.6x after. The speculation gate must test the bottleneck regime, not the load.
3. **The dispatch handshake is no longer the bottleneck.** Measured 0.24 us spin barrier vs 16.9 us std barrier; 48 dispatches = 0.05% of a step. The remaining sync cost is straggler wait and shared-counter contention (91 ns vs 3.6 ns per op).
4. **KV capacity is an admission and prefill lever at 3M params, not a decode-speed lever.** Weights are ~85% of decode bytes in the serving regime (Gemma 4 K=V), and KV concurrency stops helping at CPU saturation (Write, Return, Reserve).
5. **Structured decoding is the one place acceptance is guaranteed.** Forced runs are already batched; the remaining frontier is branchpoints, where the grammar, not a model, is the candidate generator.
6. **Layer skipping is a routing problem before it is a FLOP problem.** Skipping without route-cohort execution can decode slower than the base model (vSkipper).
7. **Quantization is a quality-gate decision after the kernel shape is fixed.** Once compute-bound, f16/int8 give <15%; the gate must be per-behavior (Compression Tax), not aggregate perplexity.

## Prototypes and measurements (all local, CPU-only)

| Prototype | Result |
|---|---|
| `prototypes/super-decode/rust-dispatch` (spin vs std barrier, counters) | 0.24 us vs 16.9 us per dispatch at 8 threads; shared counter 91 ns/op vs per-thread 3.6 ns/op |
| `.../rust-dispatch` rowblock (12.6 MB band, 128 rows) | per-row 261.2 ms -> block8 56.0 ms = **4.66x**, exact parity; block16 69.9 ms (worse) |
| `.../decode-model` (cost model calibrated to 22.9 ms/128 rows) | compute floor 7.0 ms = 3.25x; spec token-major 0.15-0.79x vs band-major 1.11-2.39x |
| `.../prefix-admission` (multi-tenant sim) | 527/1013/1151 tok/s vs 275 no-cache at 2000/3000/6000 pages; tenant cap -11% at 2000; over-reserving KV collapses to no-cache |

Proofs: `proofs/super-decode/BandSchedule.lean` (Lean 4.37.1, core only, compiles clean) - sweep count `ceil(R/B)` is sufficient and minimal; band-major verify is one sweep while token-major is `K+1`; for a layered band DAG the makespan bounds both the critical path and total work / workers.

## Where the literature disagrees, and why

- **Speculation:** SubTernary 3.99x, Cassandra 2.41x, PAN-SD 12.24x at batch 1 vs RegLUT 0.41-0.62x and Rebar's 0.43-0.52x. Draft latency and verify layout decide; batch size and acceptance explain the rest.
- **Batching:** throughput always rises with rows, but Nightjar shows speculation flips sign with load, and Prefix-Cache Thrashing shows unbounded concurrency can collapse throughput.
- **Quantization:** FairyFuse/RegLUT find CPU kernel wins from compression, while MemVanta and the Gemma KV result show memory savings can cost throughput. The difference is whether the bottleneck is bytes or instructions.

## Residual

- The rowblock prototype is single-threaded and uses a synthetic band, not the decoder's real weights; the multi-threaded, real-band version was not run (no product-code edits allowed here).
- Acceptance rates per grammar state were not measured on the real checkpoint; finding 04's 1.3-2.0x is conditional on frontier statistics that still need a trace.
- L2 miss rates for finding 06 were not measured; the prediction is deliberately falsifiable.
- Lean proofs cover scheduling arithmetic, not the numerical parity of row packing.
- Four deep-read candidates (2609.38386, 2610.39216, 2605.16786, 2609.33184) were in the prior `inference-speed` scan; this scan's full-text set covers 36 others.

**Do this first (30 minutes):** add a block8 row-packed matmat behind a flag and run the existing parity gate on one band; expected >=3x on the kernel and exact logits.
