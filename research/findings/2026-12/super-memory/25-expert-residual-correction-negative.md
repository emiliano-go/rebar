# 25 - Expert-residual correction: a linear correction does not improve the 1-expert map

**Claim.** The best 1-expert approximation (top-1 routed expert, KL .0169 on the
extended set) cannot be improved by fitting a linear residual `W_corr x` to the
difference between the full pool and the top-1 output. Measured: the corrected
map has KL **.021814**, worse than top-1 alone (.016885), at the same pool cost.
The 1-expert branch is closed: linear residual worse, distilled student worse
(KL .1495), top-1 itself 16.9x above the .001 gate.

**Why this is not a retest.** It is a different mechanism, not another run of
top-1: the model output is `expert_top1(x) + W_corr x`, with `W_corr` fitted by
ridge regression on TRAIN activations to the full-pool residual. It tests
whether the missing second expert is linearly recoverable from the input. The
answer is no, which is information about the pool's nonlinearity, not a
re-measurement of top-1.

**Cross-domain inputs.**
- `super-memory/24`: top-1 composes with row packing (1.353x) but KL .0169 fails
  the .001 gate.
- `super-memory/23`: equal-mean map KL .0155 but no speed over packing.
- `2612.12340` residual-aware sparsification: protect principal subspaces during
  sparsification; the residual is not isotropic.
- `2608.02703` ARCHead: activation-metric residual correction for output heads.
- `2610.32243` BiLoCo: binary low-rank corrections for post-training quantization.
- The shipped pool's routed mix is nonlinear (SwiGLU x top-k weights); a linear
  correction can only recover the part of the residual that lies in the input's
  linear span.

**Pre-registered gates (before the run).**
- Quality: KL <= .005.
- Speed: pool time <= 1.1x the top-1 pool time.
- Promote only if both pass; close if quality fails.

**Measured.**

Command (extended 19-text held-out set, one torch thread):

```
TMPDIR=/data/agent-work/tmp .venv/bin/python pool_elision_grouped.py \
  --sections quality,speed --threads 1 --out .../pool-elision-erc
# exit 0
```

| Variant | KL | top-1 | pool ms |
|---|---|---|---|
| full pool | - | - | 100.032 |
| row-packed exact | **0** | **1.0000** | 93.455 |
| top-1 routed expert | .016885 | .9437 | 53.366 |
| top-1 + linear residual | **.021814** | **.9442** | 53.334 |
| equal mean routed 2 | .019377 | .9495 | 94.317 |
| student h64 | .149507 | .8613 | 3.575 |

Quality gate **FAILS** (.0218 > .005); speed gate passes trivially (53.334 vs
53.366 = 1.00x). No promotion.

**Reading.** The linear residual is slightly worse in KL and only .0005 better
in top-1: it overfits the TRAIN residual and adds nothing on TEST. The residual
between the full pool and top-1 is not linearly predictable from the pool input;
the second expert contributes through a nonlinear gate. A nonlinear correction
is the student, which is far worse (KL .1495). So the 1-expert frontier is
closed at KL .0169, and the .001 gate cannot be met by this family.

**Lean.** `QualityGate.lean` (Lean 4.37.1 core, exit 0) records that the
residual variant dominates neither top-1 nor vice versa: higher KL (.0218) but
higher top-1 (.9442 vs .9437).

**Residual.**
- One ridge fit (MSE on pool output), one arm, one residual feature (x itself).
- A KL-fitted residual or a router-conditioned residual could differ, but that
  is a new mechanism with its own test.
- Shared host; quality is deterministic, speed is not used for the verdict.

## Cycle-20 update: the router-conditioned residual is dominated too

Mechanism: `expert_top1(x) + W_pair x`, where `W_pair` is a separate ridge-fitted
residual map for each routed expert pair (6 pairs, 16k parameters per layer per
pair, `min_rows=48`). This was the "genuinely new KL-fitted or router-conditioned"
variant allowed after the global residual failed.

Command: `pool_elision_grouped.py --sections quality,speed --threads 1 --out
.../pool-elision-router-erc`, exit 0, 19 held-out texts.

| Variant | KL | top-1 | pool ms |
|---|---|---|---|
| full pool | - | - | 102.889 |
| top-1 routed expert | .016885 | .9437 | 49.248 |
| top-1 + global linear residual | .021814 | .9442 | 50.314 |
| top-1 + pair-conditioned residual | **.027990** | **.9365** | **64.211** |

Both gates fail: quality .0280 > .005, and pool 64.211 ms > 1.1 x 49.248 = 54.17 ms.
Plain top-1 *dominates* the pair-conditioned variant (lower KL and higher top-1),
which `QualityGate.lean` records (`Dominates 16885 9437 27990 9365`, exit 0).
The residual cluster is closed: no linear, pair-conditioned or student correction
beats top-1's .0169, and none approaches the .001 gate.
