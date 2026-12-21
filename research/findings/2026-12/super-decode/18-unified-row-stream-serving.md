# 18 - Unified row stream: prefill and decode in one band sweep

**Cycle 4. Rank 1 - justifies a larger test. Expected 10-18x serving throughput and p99 from 1.29 s to tens of ms.**

## Claim
The decoder's measured multi-row cost is far ahead of the serving path: 353 rows/s served at 64 in-flight sessions versus 6,333 rows/s in the band-chunked 64-row kernel at one thread (multirow test). Raising the serving cap from 16 to 64 bought only 1.18x throughput (48.3 -> 57.0 req/s) while p99 rose 2.5x (511 -> 1,292 ms), so the path is per-request-overhead bound, not batch-size bound. The fix is a batched serving loop that treats prefill and decode as one row stream per band, with prefill sliced at band boundaries.

## Cross-domain evidence
- multirow-serving REPORT: 5.59k tok/s is the 128-row kernel figure (128/22.9 ms), not serving; real serving is 353 rows/s at cap 64, p99 1.29 s; multi-row is 2.0-2.9x cheaper than the same rows one at a time; f16 does *not* compose (0.76x at 64 rows, saturation 4,884 vs 6,847 rows/s).
- prefix test: the Rust CPU serving path serializes under `_DECODE_LOCK`; no multi-row step in `decode_many`.
- Write, Return, Reserve (2612.02487): extra concurrency helps only below CPU saturation.
- Premix (2612.17776) and Mark Now, Sweep Later (2612.28038): agent traces are 96% reusable prefix and 1K new tokens per call, so prefill is mostly cache lookup; the remaining new-token prefill is what must interleave.
- PDScope (2610.39216) and Two Birds (2612.14893): prefill and decode want different resources on a GPU; on a CPU they are the same rows through the same weights, which is why unification is the natural CPU design.

## Novelty vs prior work
Chunked prefill and continuous batching exist in GPU serving (Orca, vLLM, Sarathi-style chunking). The novelty here is CPU-specific: (a) the band is already the scheduling quantum, so prefill is sliced at band edges and a decode never waits more than one band; (b) prefill and decode share the same weight stream, so a mixed step has no resource conflict - the GPU "prefill-decode seesaw" does not exist; (c) admission is sized by the measured row curve `T(n)=4.70+0.185n` (ridge ~25 rows), not a memory model.

## Mechanism
One step = up to `cap` rows. Rows are: every active session's next decode token, plus prefill tokens from the front of the queue, capped by a per-step prefill budget. Weights stream once per band for all rows. Band-sliced preemption: a prefill stops at a band edge if a decode row is waiting. The scheduler keeps `cap` near the throughput knee (64) for background work and near the latency ridge (~25) when interactive deadlines are queued.

## Expected effects
- Throughput: 353 rows/s -> 3,600-6,800 rows/s (10-18x) at one thread, matching the measured kernel curve.
- p99 per token: 1.29 s -> 10-30 ms (the step time at cap 64), until the offered load exceeds the kernel rate.
- TTFT: bounded by one band slice plus queue, not by a whole prefill.
- CPU: same total work; 8 threads lower wall but cost 2.6x more CPU per row (measured), so keep one thread for efficiency and more threads only for wall-clock.

## Falsifiable predictions
1. A batched serving loop reaches >=3,000 rows/s at 64 in-flight on one thread, against 353 rows/s today.
2. p99 per-token latency at cap 64 is <= 2x the kernel step time (<= 30 ms), not seconds.
3. Raising the cap from 16 to 64 raises throughput >= 2x once the loop is batched (today it is 1.18x).
4. Prefill slicing at band edges bounds decode wait by one band; whole-prompt prefill produces a p99 spike proportional to prompt length.
5. f16 lowers, not raises, saturation capacity at cap 64 (measured 0.71x); it should be enabled only when the row count is small.

## Implementation sketch and risks
A batched decoder handle with per-session KV slices, a row list per band, a prefill queue sliced at band edges, and an admission cap from the measured curve. Risks: per-session KV refcounts and rollback, fairness, head-of-line blocking from very long prompts, and the 8-thread CPU-efficiency loss. The queue simulation in `prototypes/super-decode/serving-sched` is suggestive only (it models prefill as rows and assumes FIFO); the measured serving data, not the sim, is the evidence here.

## Update: measured on the real serving loop (impl/serving-unified-rows, 53a4337c)

The loop now packs rows end to end. Measured: 64 sessions cap64 serial 384 -> **2,680 rows/s (7.0x)**, rows/step 1.00 -> **48.3**; cap64 64-request e2e p99 **1.91 s vs 13.96 s serial**. Scaling: 24 sessions 749 -> 3,164 (4.2x); 8 sessions 719 -> 2,092 (2.9x); 16 sessions cap16 720 -> 1,796 (2.5x). Mixed 48 interactive + 48 background cap64: 235 -> **1,605 rows/s (6.8x)**, e2e p99 25.5 s -> 3.73 s interactive / 3.63 s background, with max_int_sessions=25 enforced. API decode_many 20.5 -> 39.9 req/s (1.95x), 32/32 identical. Parity 8/8..64/64, **0 argmax flips in 2,048**, max logit diff ~5e-5. J1 and J2 pass; J3 >= 3,000 at n >= 24 under load (2,680 at cap64 is just below 3,000); idle 0 rows. f16 at n=8 is 2.2x, at n=24 1.3x.

Against the predictions in this finding: the 10-18x projection was too high (7.0x measured), rows/step 48.3 vs a cap of 64, and the p99 gain (7.3x) is smaller than the throughput gain. The mechanism is confirmed, the magnitude was not.

Residual named by the test: attention is serial per row (~0.6 ms/step is the next win); the Python hook covers only decode_many, not concurrent single decode; only the base checkpoint path batches.

## Update (cycle 44): step counters and kernel-bound

Rows/step 14.6/33.6/54.0 at the three loads; rows/s 1,046-1,240 / 1,704-1,816 / 1,812-1,889. Kernel share 97.0-98.5% (Python 1.1-1.8%, unattributed 0.3-0.8%). The loop is kernel-bound: further serving-side work has <3% headroom, and the kernel path (integer-dot, precision, layout) is the only lever left.
