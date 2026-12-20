# 14 - Measured model structure reorders the decode levers

**Second pass, super-transformers now available. Rank 3 of the new set. Expected: re-ranking, not a single speedup.**

## Claim
The shipped arm's measured structure - attention reach saturating at 128 bytes, a 790k-parameter expert pool that is nearly redundant, 8-bit weights robust except the tied embedding/head, and <0.13% activation sparsity - changes which decode optimizations are worth funding. KV work drops further, per-band budgets must follow measured time share rather than parameter share, mixed precision should follow measured KL contribution, and multi-byte prediction or a second block pass become affordable because dispatch is cheap.

## Cross-domain evidence
- `super-transformers` INDEX (measured on `models/rebar-intent-v3d.pt`, CPU-only): window ablation CE 7.1896 (w=32), 7.1715 (64), 7.1125 (128), bit-identical beyond 128; pool 790.5k = 25.7% of parameters, expert-off KL 0.001-0.017, routing entropy 0.82-1.21 of ln4; int8 all weights KL 0.0036, top-1 98.1%, `emb.weight` alone KL 0.0024; low-rank r=50% destructive on blocks (KL 0.3-0.7) but exactly 0 on the slow path; SwiGLU activation sparsity <0.13%; slow-path level gates 0.925/0.300/0.274/0.123; embedding stable rank 43/128.
- `super-transformers` candidates MBP-Byte (2-4 bytes per forward, decode 1.6-2.4x), LoopReBar (second block pass, zero new parameters), SGAT-Pool (replace the 4-expert pool), CopySpec (copy/engram drafts), SinkGate-Precision (sink/embedding-priority mixed precision).
- super-decode 07 (KV compression is not a decode lever) and 03 (speculation is regime-gated): a 128-byte effective window makes KV an even smaller share of decode bytes.
- super-decode 10 (qualified speculation) and 11 (provenance-typed FSM): copy drafts and grammar drafts are the same candidate source.
- super-decode 12 (per-band budgets): parameter share is not time share; the pool is 25.7% of parameters but its decode time share is unmeasured.
- `small-models-heads` finding 01 (depth split) and 04 (latent tool context): structure concentrates function; mounting K/V saves prefill.

## Novelty vs prior work
MBP-Byte, CopySpec and SinkGate-Precision are proposed from the model side; 10 and 11 from the decode side; 12 from the scheduling side. This finding joins them: it uses the measured facts to decide which combinations stack and which compete. No single source does the cross-product, and the window/pool/quantization measurements are new this scan.

## New conclusions
- **E1 The KV lever shrinks again.** With reach saturating at 128 bytes, KV per row is small; prefix caching pays for repeated *prefill*, not for long-context KV. This strengthens 07 and moves 05/13's objective to TTFT.
- **E2 Parameter share is not time share.** The pool is 25.7% of parameters and nearly redundant in function, but it may be cheap in time. Profile before redesigning: if its decode time share is below its parameter share, SGAT-Pool is a capacity/quality lever, not a speed lever.
- **E3 Quantize by measured KL contribution.** All-int8 KL 0.0036 with 0.0024 from `emb.weight`: keep the embedding/head at higher precision and quantize the blocks. This is error-budgeted mixed precision, not band-sensitivity heuristics.
- **E4 There is no free sparsity.** <0.13% activation sparsity means early exit and layer skip have nothing to skip; do not fund sparsity as a decode lever.
- **E5 MTP and loops are affordable on the dispatch axis.** 48 dispatches cost 11.5 us; an extra block pass or a multi-byte head adds dispatches, not milliseconds. The limit is compute, so pair MBP drafts with band-major verify and the qualified accept of 10.
- **E6 The slow path should get zero threads unless its gate fires.** Level gates 0.925/0.3/0.27/0.12 mean most slow-path work is idle; a budget table with a dormant row is better than a uniform share.

## Mechanism
One profiling pass over the shipped arm records, per band and per tensor group: decode time share, L2 demand misses, and output KL when that group is perturbed (precision cut or ablated). Those three numbers feed a budget table - threads by time share, precision by KL contribution, prefetch distance by working set, a dormant row for the slow path. Drafts (MTP, copy) are scheduled only into the band-major verify path, and the verifier's small-margin cases go to the qualified-branch act. Every reallocation is gated on the battery before it is adopted.

## Expected effects
- int8 blocks + f16 embedding/head: 1.5-2x fewer weight bytes with most of the 8-bit KL removed; decode gain limited by the compute floor (01).
- MBP-Byte + band-major verify + qualified accept: 1.6-2.4x at k=2-4 in the bandwidth-bound regime; not multiplicative with 8-row packing.
- Pool redesign: quality/capacity win; speed only if its time share exceeds its parameter share.
- Slow-path zero threads: <1% speed, no quality change.

## Falsifiable predictions
1. Keeping `emb.weight` and the head at f16 while quantizing blocks reduces KL by >=70% versus all-int8 at nearly the same byte reduction.
2. The expert pool's decode time share is below 25.7% (its parameter share); if it is above, SGAT-Pool is also a speed lever.
3. MBP-Byte with token-major verify is <1x, with band-major verify 1.5-2.4x at k=2-4; the pairing decides.
4. Early exit / layer skip on this arm is <=1.0x because there is no activation sparsity to exploit.
5. Setting the slow path's thread budget to zero changes decode by <1% on ordinary text.

## Implementation sketch and risks
Profile per band and per tensor group; add an int8-with-f16-embedding path; pair MBP or copy drafts with band-major verify. Risks: MBP and LoopReBar are training changes, so speed claims are conditional on retraining; measurements come from one shipped arm; int8 quality needs the battery and per-behavior gate (Compression Tax); the pool's functional redundancy does not prove its time is small.
