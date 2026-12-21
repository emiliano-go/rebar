# 15 - Pool elision and distillation: the 56% hot spot is functional, not free

**Cycle 3. Bold mechanism tested and not yet justified: KL stays 100x above the parity budget.**

## Claim
The shared expert pool is 25.7% of parameters but 56.1% of decode CPU (measured-structure test), so replacing it with a cheap dense map could nearly halve decode time. Tested on the shipped arm: no cheap map reaches parity, and the 56% share is partly a torch-dispatch artifact. The next test is a fused pool kernel and a learned student, not elision.

## Cross-domain evidence
- measured-structure report: pool 56.1% of decode CPU (54.6-59.2% over 4 runs); expert-off ablation KL 0.001-0.017 (super-transformers INDEX); routing entropy 0.82-1.21 nats of ln4; 2 of 4 experts nearly dead at L7.
- `super-transformers` SGAT-Pool candidate: replace the 4-expert SwiGLU pool with many small experts, routed by entropy.
- super-decode 01 (row-packed band sweeps): the kernel shape, not the parameter count, decides.

## Novelty vs prior work
SGAT-Pool redesigns the pool for quality; this measures whether the pool's *function* can be elided at fixed quality. No scanned paper reports the routed-pool output being reproduced by a dense map on real hidden states.

## Mechanism and prototype (local, CPU, 1 thread)
Captured 136 pool calls over 10 texts, then replayed variants through the real arm and measured final-logit KL / top-1 vs the full model:

| Variant | KL | top-1 | Cost |
|---|---|---|---|
| single expert | 0.364 | 0.766 | 1 expert |
| mean of all 4 experts | 0.218 | 0.812 | 4 experts |
| equal mean of the 2 routed experts | **0.0132** | **0.960** | 2 experts, no router |
| per-layer least-squares linear map | 0.0476 | 0.897 | 16k MACs, ~55x cheaper |
| distilled SwiGLU student (hidden 64, 199k params) | 0.0189 | 0.917 | 199k params |

The pool itself times at 0.74 ms/call in one run and 0.044 ms in another on the same input; the variance is host contention, and the student was only 1.08x faster in the paired measurement. Treat the time share as uncertain until re-measured on a quiet host.

## New conclusion
The router is doing real work (one expert is far worse than the routed mix), and the pool is not elidable at the current quality budget: the best cheap approximation is KL 0.013, an order of magnitude above the all-f16 KL (6e-6) and well above a 0.001 gate. Distillation to 199k params is possible but does not yet show a speed win. The pool's 56% share should be attacked as a *kernel* problem (fuse the two routed SwiGLU experts into one small GEMM, keep the router) rather than as an architecture problem.

## Expected effects
- Fused 2-expert kernel: pool time toward the 2-expert FLOP floor; decode 1.2-1.5x if the share is real.
- Elision: no.

## Falsifiable predictions
1. A fused two-expert kernel beats the current pool by >=1.5x in pool time with bit-comparable output.
2. A distilled student at hidden 128 reaches KL < 0.005 but is not faster than the fused pool.
3. The pool's time share on the Rust decoder is lower than 56% (the torch number includes per-op dispatch).

## Implementation sketch and risks
Fuse routing, both SwiGLU activations and the weighted sum into one kernel; keep the router. Risks: over-fitting a student to 10 texts; quality gate must be per-behavior; the 56% share may not transfer to the Rust path.
