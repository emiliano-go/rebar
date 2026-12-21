# 35 - Ranking integer-dot outcomes by decision value

**Cycle 35. Analytic while the larger test runs. Direction open-not-confirmed.**

## Claim
The larger test can return seven outcomes (34). They are not equally informative: the end-to-end Amdahl number and the battery decide the program, while L2 misses and tail waste only tune the kernel. Pre-committing the response to each keeps the result from being reinterpreted after the fact.

## Ranking (decision value, highest first)
| Rank | Outcome | Threshold | Pre-committed response |
|---|---|---|---|
| 1 | e2e gain | <1.2x -> stop; 1.2-1.5x -> keep as a kernel but shift effort to serving (18); >=1.5x -> combine with multi-row | Kernel work alone cannot carry the project if e2e is low |
| 2 | Battery regression | any regression beyond the mixed-int8 KL budget -> close | Quality is the non-negotiable gate |
| 3 | Activation-quantization KL | >0.01 -> per-channel scales; >0.02 -> close | Decides whether u8 activations are usable |
| 4 | L2 demand-miss | >=20% -> close the L2-residency claim, keep integer-dot | Only the residency rationale dies |
| 5 | Zero-point bias | >1e-3 -> fix and rerun parity | Implementation bug, not a direction failure |
| 6 | Thread CPU efficiency | CPU/row >2x for <2x wall -> report 1-thread numbers | Reporting choice |
| 7 | Tail waste | >12% at common R -> scalar tail | Micro-optimization |

## New conclusion
The integer-dot direction's expected value is dominated by outcome 1: even a perfect kernel gives 1.2-1.5x e2e if matvec is 60-75% of the step, which is below the 5.5x already measured as reachable in the serving loop (18). The correct portfolio is therefore serving-first, with integer-dot as a multiplier only if it clears the battery.

## Falsifiable predictions
1. If the e2e gain is <1.5x, the serving-loop candidate (18) still has more headroom than any further kernel work.
2. The battery, not L2 misses, is the outcome most likely to close the direction.
3. Fixing the zero-point bias changes parity but not speed.

## Residual
Analytic. The larger test decides; this finding fixes the interpretation of each result in advance.

## Realized outcome (cycle 45)

The e2e result is 0.40x, below the 1.2x stop line: per the pre-committed ranking, integer-dot stays a kernel-only artifact and the program's effort returns to the kernel path with a different representation. The best exact-parity kernel is YMM16 at 3.45x (1t) / 1.82x (8t); the fast 8-bit path is not exact.

## Final (cycle 56)

Closed. The e2e result (0.756x int8, 0.745x weight-only) is below the 1.2x stop line and far below the 1.8x bar, despite a 3.42x YMM8 register tile. Effort returns to non-intdot exact-arithmetic mechanisms.
