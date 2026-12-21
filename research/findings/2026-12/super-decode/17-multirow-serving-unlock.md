# 17 - The serving unlock: multi-row steps plus f16 weights

**Cycle 3. Rank 1 of the new set - the candidate that justifies a larger test. Expected 5.5-7.6x throughput and p99 from seconds to tens of ms.**

## Claim
The decoder-level row cost is already measured and strongly sublinear, but the Rust CPU serving path serializes requests (`_DECODE_LOCK`; `decode_many` falls back to per-row, per the prefix test). Making the step multi-row end to end - one weight pass per band for all sessions - and storing weights in f16 turns the measured row curve into a 5.5-7.6x serving gain.

## Cross-domain evidence
- specgate cost on the real decoder (1 thread): T(1)=1.53 ms, T(8)=5.99, T(16)=7.36, T(32)=11.58, T(64)=17.65 ms; fit T(n)=4.70+0.185n, ridge ~25 rows; per-row cost falls from 1.53 to 0.276 ms (5.5x).
- f16 at one thread: 0.624 ms vs 1.530 ms = 2.45x; per-band test: 3.0x (512) / 3.5x (2048) decode, 0.89-0.91x prefill.
- prefix test: the Rust CPU serving path has no multi-row step and serializes under a lock.
- `inference-speed` 02 (batching) and Write, Return, Reserve (2612.02487): concurrency helps only while CPU has spare capacity.
- Nightjar (2512.22420): speculation flips sign with load; batching does not.

## Novelty vs prior work
Continuous batching (Orca, vLLM) batches at the serving layer, and Rebar's decoder already has batched rows at the kernel level. The novelty for Rebar is closing the gap between the two: a per-session batched handle with block-coverage admission on a CPU, driven by the measured row curve rather than a GPU memory model. The CPU-specific part is that weights are shared and cache-resident, so row batching reduces weight traffic per row instead of hiding latency.

## Mechanism and prototype
Queue simulation over the measured T(n) points (`prototypes/super-decode/decode-model/serving_queue.py`), Poisson arrivals, FIFO, cap = max rows per step, f16 = half the row term:

| offered rows/s | serialized: thr / p99 | batched cap64: thr / p99 | batched cap64 f16: thr / p99 |
|---|---|---|---|
| 1,000 | 654 / 10.4 s | 997 / 12.3 ms | 997 / 10.6 ms |
| 3,000 | 654 / 70.5 s | 2,978 / 24.2 ms | 2,978 / 13.7 ms |
| 5,000 | 654 / 131 s | 3,625 / 7.4 s | 4,979 / 18.9 ms |

At 5,000 offered rows/s the f16 batched policy is 7.6x the serialized throughput with a p99 3,900x lower. Cap 16 collapses at 3,000 offered (p99 7.3 s), so the cap must follow the ridge, not a small constant.

## New conclusion
The largest measured lever is not a kernel at all: it is that the row-scaling curve exists but is not reachable from serving. f16 and multi-row are complementary (bytes x rows), and both are already supported at the decoder level. This is why it is not incremental: it removes the serialization assumption rather than tuning a constant.

## Expected effects
- Throughput 5.5x from batching alone at 64 rows; 7.6x with f16 at high load.
- p99 per token from seconds to 10-25 ms.
- CPU: same total work; RSS: f16 halves weights (20.1 -> 14.0 MB measured in the negative test).
- Prefill pays 0.89-0.91x with f16, so keep prefill f32 if it dominates.

## Falsifiable predictions
1. End-to-end batched serving sustains >=3,000 rows/s at 3,000 offered with p99 < 50 ms.
2. f16 raises the saturation throughput by >=1.3x (from ~3.6k to ~5k) with unchanged output.
3. Cap 16 collapses under 3,000 offered while cap 64 holds (queueing, not kernel).
4. Raising the cap beyond 64 gives <10% more throughput (the measured slope).

## Implementation sketch and risks
A batched decoder handle with per-session KV slices, block-coverage admission (08), one weight pass per band, f16 weights, the fused pool kernel (15). Risks: KV refcounts and rollback per session, fairness and head-of-line blocking from a long prefill, p99 driven by prefill rather than decode, and the ambiguity of which serving path produced the reported 5.59k tok/s - resolve that first.
