# 08 - Coverage before utilization: fill 8-row blocks before admitting more sessions

**Second pass. Rank 2 of the new set. Expected: 5-15% at non-multiple-of-8 batch sizes.**

## Claim
Multi-session decode has the same coverage/utilization split the memory findings report for recall: below the row-coverage knee a weight sweep is underfilled and each extra row is nearly free; above it, compute and cache traffic bind. Admission should fill 8-row blocks per band before adding sessions, and should measure which regime is active rather than assuming.

## Cross-domain evidence
- `memory-organs` finding 10 (coverage is the binding constraint): MAB coverage 19-45% vs utilization 80-90%; LoCoMo Cat 5 had gold turns present in 155/156 failures. The recurring split is "did the evidence arrive" vs "was it used".
- `super-memory` C1 (five-gate admission) and C5 (structure is scale-conditional): gates fail independently; explicit state substitutes for reader capacity at small scale.
- super-decode 01 (row-packed band sweeps) and the decode cost model: step time `T(n) = T0 + c*n`; throughput `n/T(n)` rises until `T0` is amortized.
- `inference-speed` 02 (batching): throughput rises with batch but latency and prefill interference rise too.
- Write, Return, Reserve (2612.02487): extra KV concurrency helps 1.17-1.26x only below CPU saturation.

## New conclusion
The speed analogue of "coverage before utilization" is **block coverage before row count**: with 8-row register blocks the amortization unit is 8 rows per band, so a batch of 13 rows pays for 16 rows of work in the worst band while a batch of 16 pays for 16. The metric to optimize is filled blocks per band, not rows. That is a different objective from both the serving literature (batch size) and the memory literature (evidence coverage), and it predicts a sawtooth throughput curve in `n mod 8` that a plain `T(n)=T0+c*n` model cannot express.

## Novelty vs prior work
Continuous batching (Orca, vLLM) optimizes rows per step by throughput; the memory scans optimize evidence coverage. Neither defines coverage for a *blocked* kernel. This finding makes the block the coverage unit and predicts a period-8 sawtooth, which no batching paper models.

## Mechanism
Per band, maintain a row list; admit sessions while any band's block is partially filled; otherwise queue. Combine with prefix admission (05): a prefix page is worth keeping only if it does not prevent completing a block (that is, if rows are the binding resource). Measure `dT/dn` per row; when it flattens, stop admitting.

## Expected effects
- 5-15% throughput at `n mod 8 != 0`, zero at multiples of 8.
- CPU/RSS unchanged; latency per request unchanged (same rows served, fewer wasted lanes).
- At very low `n` (<8), padding waste dominates: block8 can be slower than per-row (local prototype: rows=1, block8 19.0 ms vs per-row 7.3 ms under load), so use a scalar tail below 8.

## Falsifiable predictions
1. Throughput vs `n` has a sawtooth with period 8 after block packing; the minima are at `n mod 8 = 1`.
2. Filling a partial block with a queued session reduces time per served token; adding a 9th row to a full block does not.
3. The knee `n*` measured from `dT/dn` predicts the optimum batch better than a fixed cap of 32 or 128.
4. Prefix-cache capacity competes with block completion: under tight memory, reserving for full blocks beats hit-max.

## Implementation sketch and risks
Row-list per band, block-completion accounting, admission queue. Risks: measuring `dT/dn` online is noisy (10% at 8 threads per `inference-speed` 14); a sawtooth may be lost in noise, so average over many steps; padding waste below 8 rows must fall back to a scalar path.
