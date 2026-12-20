# 03 - Regime-gated speculation with band-major verification

**Rank 3. Expected: 1.5-2.4x in the bandwidth-bound regime at acceptance >=0.5; a loss if left on after row packing.**

## Claim
Speculation is a weight-reuse mechanism, not a latency trick. It pays only when the verify pass reads the weights once for all K+1 tokens (band-major) and the decode step is still weight-traffic bound. The gate should be "is the step bandwidth-bound", not "is the load low".

## Cross-paper evidence
- Nightjar (2512.22420): speculation improves throughput in low-load memory-bound serving and *degrades* it in high-load compute-bound serving because verification is not free; adaptive on/off gives +14.76% throughput, -20.18% latency.
- PAN-SD (2612.01605): position-aware n-gram drafting raises acceptance in every configuration and reaches 12.24x at batch 1; a draft-model baseline is slower than autoregressive in 53 of 60 configurations - draft *latency*, not draft quality, decides.
- SubTernary (2610.28671): a unified graph cache and transactional KV isolation contribute 35.0% of throughput while the ternary kernel adds 6.0%; context switching between draft and target is the killer.
- Cassandra (2605.26558): self-drafting reuses the target's weights/KV and reaches 2.41x without training.
- FlexEE (2609.17008): early-exit self-speculation gives 1.27x/3.16x with 0% offload, 1.25x/2.83x at 50%.
- RegLUT (2612.08817): with a small model, speculation was itself slower (0.41-0.62x); the authors claim no speedup from it.
- Local specbench (repo): prompt lookup, k=8/32/64 -> 0.52x/0.45x/0.43x; verify chunks of 4-9 tokens "only amortize at chunk>=64".
- Cost model (`prototypes/super-decode/decode-model`, measured dispatch constants): token-major verify 0.15-0.79x; band-major verify 1.11-2.39x at alpha=0.5, best at K=2, degrading by K=8 as compute takes over.

## Novelty vs prior work
GaaD (2611.28349) merges grammar-forced tokens into the draft row but does not change verify layout. Nightjar gates on load; PAN-SD improves the draft. This finding ties the gate to the *bottleneck regime* measured from step cost (weight traffic vs compute vs dispatch) and makes band-major verify the precondition, with the explicit prediction that row packing (finding 01) turns speculation from a win into a loss because it moves the step to the compute side of the ridge.

## Mechanism
Draft from the grammar FSM and prompt n-grams (zero parameters), verify K+1 tokens with rows packed per band (finding 01), accept the longest matching prefix, roll back KV. Gate: estimate weight-traffic time and compute time for the current row count; enable only if traffic > compute and acceptance EMA >= 0.4.

## Expected effects
- At 128 rows, alpha=0.5, K=2: ~1.7x before packing, ~0.6x after packing (model output).
- At batch 1, alpha=0.8, K=2: ~2.2x band-major vs ~0.8x token-major.
- CPU: K+1 rows of compute per verify; RSS unchanged.
- Acceptance on repair shapes was low in the repo; grammar drafts should raise it on structured spans only.

## Falsifiable predictions
1. Band-major K=2 at alpha>=0.5 is >=1.5x; token-major at the same alpha stays <1x.
2. After 8-row packing, the same speculative config is <=0.8x (compute-bound) - the gate must flip off.
3. Acceptance measured per grammar state is higher on forced/structured spans than on free text; a grammar draft beats prompt lookup there.
4. Speculation with a learned draft (extra weights) loses to a zero-parameter draft at this model size.

## Implementation sketch and risks
Draft queue -> band-major verify -> longest-accepted-prefix commit -> KV rollback. Risks: rejection rollback cost (transactional KV, SubTernary), acceptance collapse on repair prompts, and the temptation to enable it unconditionally after a batch-1 benchmark.
