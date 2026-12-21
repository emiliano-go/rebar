# Super-gap: LME answer formation and synthesis

Worktree `/data/agent-work/wt-super-gap-lme-formation`, base `ee83acb8`, 2026-12-20.

## The wall, restated with local measurements

| Measurement | Value | Source |
|---|---|---|
| LME-S EM / F1 / local judge | .2617 / .3497 / .3574 | shipped arm (brief) |
| Heldout EM | .2289 | shipped arm (brief) |
| Fused-pool gold recall | .178 | sibling finding 13 |
| Emitted answer equals a fused candidate | .007 | sibling finding 13 |
| Gold answer verbatim in the evidence sessions | .466 | this work, 500 cases |
| EM given the gold string is present | .386 | this work, 500 saved rows |
| EM given present, multi-session | .182 | this work |
| EM given present, temporal | .300 | this work |
| Gold answers not verbatim | .534 | this work |
| Non-verbatim by form | sentence 62, short 71, number 41, preference 29, abstain 29, list 28, other 7 | this work |
| Exact gold recall of the manufactured pool | **.514** | this work (v3) |
| r@25 of the same pool under a rule prior | **.098** | this work (v3) |

Two separate ceilings: **presence** (.466 verbatim; more with manufacture) and
**formation** (of the present ones, .386 are emitted correctly). Selection and
ranking act only inside both.

## Findings

| # | Finding | Promise | Evidence |
|---|---|---|---|
| [01](01-manufacture-widens-the-pool-but-not-its-selectability.md) | Manufacture widens the pool (exact recall .514) but a lexical/type prior selects only .098 @25; the binding bottleneck is operand binding, not the answer algebra | High (diagnostic) | 500-case probe + 32-case binding ablation |
| [02](02-cap-certified-answer-programs.md) | CAP: the reader emits a typed answer program, the executor manufactures the value, and every value carries a manufacture certificate | Very high | probe + 3 prior systems |
| [03](03-tsr-typed-selectability-ranker.md) | TSR: rank by the certificate (operator type, operand authority, recompute), not by string similarity; surface-form typing measurably fails | Very high | probe (.514 pool vs .098 selected) |
| [04](04-aac-admissible-answer-compilation.md) | AAC: compile the value closure into a grammar; a delivery layer with **zero** independent EM gain (0 form-only losses measured) | Medium (conditional) | 500-row form-loss count + decode findings |
| [05](05-awa-answer-witness-algebra.md) | AWA: absence and preference are answer acts with witnesses (nearest mention; positive/negative criteria), not failed lookups | Medium-high | 29 abstain + 30 preference rows |
| [06](06-negative-results.md) | Six measured negatives: counterfactual stability, surface typing, object binding, dedupe, wider-pool dilution, grammar-only decoding | - | executed probes |

## Executed

```
TMPDIR=/data/agent-work/tmp python3 research/prototypes/super-gap-lme-formation/frb.py --out .../frb_v3.json          # exit 0
TMPDIR=/data/agent-work/tmp python3 research/prototypes/super-gap-lme-formation/frb.py --arm oracle --out .../frb_oracle_v2.json  # exit 0
TMPDIR=/data/agent-work/tmp python3 research/prototypes/super-gap-lme-formation/bind.py                             # exit 0
TMPDIR=/data/agent-work/tmp python3 research/prototypes/super-gap-lme-formation/dar.py                              # exit 0
```

## Residual

- The probe measures formation from the dataset's evidence sessions; the
  LongMemEval oracle file contains only those sessions (1.90 per case), so it is
  not an end-to-end LME run and has no distractor arm.
- Matching is strict (answer-level); containment of a gold inside a longer
  candidate is not counted as a hit.
- The binding ablation has 32 money-answer cases; per-type conclusions are
  directional, not significant.
- The ranker is a hand-written prior, so r@k is a floor for a trained ranker,
  not a ceiling.
- No model was run: every expected-effect number is a prediction with a
  falsifier, anchored on the measured pool ceilings.
