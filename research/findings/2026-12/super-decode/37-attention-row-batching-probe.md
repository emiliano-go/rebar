# 37 - Attention row batching is 3.4x even with private KV; the 5% bar hinges on the segment share

**Cycle 43. Fresh arXiv ingestion + local probe. Measured kernel, open segment share.**

## Claim
Batching the attention sweep across rows - instead of looping rows and doing one 128-wide score-softmax-mix per row - is 3.39x faster at Rebar's geometry even when every row keeps its own KV, and 3.56x when KV is shared. The gain is vectorization across rows, not KV deduplication. Whether that clears the >=5% rows/s bar depends only on the attention segment's share of the 18.0 ms step: it needs >=0.9 ms.

## Fresh ingestion (cycle 43, 25 papers recorded in papers-read)
Query: attention batching / PIM / compiler-runtime. Relevant reads:
- 2612.30315 MappedAttention: sparse-attention router scans dominate (32.3% at 1M tokens) - at tiny windows the per-row loop, not the math, is the cost.
- 2612.25078 Estimating LLM Serving Latency Near and Beyond the Training Data: latency estimates degrade when extrapolated beyond measured configurations - a caution for T(n) beyond 128 rows.
- 2612.28739 FastRebase and 2612.27979 Tracking Evolving Subspaces: fixed-size recurrent state traffic during batched decoding - batching changes memory traffic, not just FLOPs.
- 2612.24686 Optical broadcast memory: prefill is the harder half when weights are broadcast - a reminder that weight movement dominates.

## Novelty vs prior work
Serving engines batch attention across requests, but the Rebar-specific question is whether the CPU win comes from shared KV (prefix pages) or from row vectorization. The probe separates those two, which the pending real-loop test conflates.

## Mechanism
`prototypes/super-decode/attention-batch/attn_batch_probe.py`: R=48 rows, H=4 heads, W=128 window, D=32. per_row loops rows/heads; batched_private uses einsum over rows with private K/V; batched_shared reuses one K/V for all rows. numpy, 1 BLAS thread, median of 300.

| kernel | ms | speedup |
|---|---|---|
| per_row | 3.015 | 1.00x |
| batched_private | 0.889 | 3.39x |
| batched_shared | 0.846 | 3.56x |

## Expected effects
- Kernel: 3.4x regardless of KV sharing; sharing adds only ~5%.
- Step: saves `0.6 x attention_ms`. At 0.6 ms attention that is 0.4 ms (2.2% of 18.0 ms); at 3.0 ms it is 2.0 ms (11%).
- CPU/RSS unchanged.

## Falsifiable predictions (pre-registered)
1. Attention batching clears >=5% rows/s iff the measured attention segment is >=0.9 ms/step.
2. If the attention segment is <=0.45 ms/step, the maximum gain is <=2.5% - kill the direction.
3. Shared KV adds <=10% over private KV batching; if it adds more, KV dedup, not vectorization, was the mechanism.
4. The step-level instrumentation (36) will show attention is not the largest outside-kernel segment; Python or KV is predicted to be >=3 ms and >=2 ms.

## Implementation sketch and risks
Batch rows per head, loop window positions, keep softmax row-wise, reuse the K/V load across rows. Risks: the measured 18 ms step may not contain 3 ms of attention (the probe is a kernel, not the loop); numpy BLAS differs from the Rust kernel; the real loop's attention may already be partly batched.

## Status separation
- Measured: the probe kernel ratios above.
- Modeled: the step-level saving as a function of the segment share.
- Open: the real attention segment share (instrumentation 36 / 5213's test).

## Result (cycle 44): KILLED by the real test

Row-parallel attention was measured in the real loop and is 2-9% *slower* at 8 threads (385 -> 377, 410 -> 376 rows/s) and within noise at 1 thread (2,565/2,570 then 2,613/2,380). The attention share is 2.41-3.08 ms of 23.7-29.9 ms (8-12%), 4-5x larger than the 0.6 ms premise. Parity 16/16, 0 argmax flips.

So the numpy probe's 3.39x did not transfer: the Rust attention path is already efficient, and batching it adds overhead. The pre-registered >=5% bar was not met (the <2% kill rule fired). The probe was still useful - it pre-registered the kill - but it overestimated the transferable gain.
