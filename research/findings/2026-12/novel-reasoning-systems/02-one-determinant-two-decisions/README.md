# 02 - One determinant, two decisions

**Claim.** Whether a capture-recapture estimate of a candidate pool is optimistic or
conservative, and whether a second verifier is worth gating on, are decided by the same
quantity: the sign of `a*d - b*c` for the relevant 2x2 table. The two readings are opposite,
so a pool that is safe to certify with Lincoln-Petersen is exactly a pool where the second view
adds nothing as a gate.

**Confidence.** High for the algebra (machine-checked), high for the measured LME tables,
medium for the generalisation from 120 labelled cases.

## Novelty versus prior work

- Nine Judges ([2605.29800](https://arxiv.org/abs/2605.29800)) measures correlated judge
  errors with Kish effective sample size: 9 judges are worth about 2 independent votes.
- VoirDire ([2611.00491](https://arxiv.org/abs/2611.00491)) shows observational judge outputs
  cannot identify nuisance directions, and calibrates with paired interventions.
- The NER recall audit ([2612.25443](https://arxiv.org/abs/2612.25443)) proves classical
  capture-recapture fails with two errors of opposite sign and that shared misses cannot be
  corrected from outputs alone.
- Verifier errors in RLVR ([2609.35677](https://arxiv.org/abs/2609.35677)) characterise when
  reward rises while correctness falls.

The cross-product identity itself is folklore in capture-recapture. The contribution here is
treating it as **one decision rule across two subsystems** (pool certification and verifier
admission), proving it in Lean, and checking both readings on the same saved rows. To our
knowledge the "positive dependence helps certification and hurts admission" tension has not
been stated as a single sign.

## Mechanism

For a 2x2 table `a b c d` with `N = a+b+c+d`, `n1 = a+b`, `n2 = a+c`:

```
a*N - n1*n2 = a*d - b*c
```

- **Capture-recapture reading** (`a` both captured, `b` only view 1, `c` only view 2, `d`
  neither): `a*d >= b*c` is non-negative dependence, and then `n1*n2/a <= N`:
  Lincoln-Petersen underestimates. `d` is unobservable from the pool, which is why a small
  audit is required to know which side of the sign you are on.
- **Admission reading** (`a` wrong and both accept, `b` wrong and only view 1 accepts,
  `c` correct and both accept, `d` correct and only view 1 accepts): gating on "both accept"
  beats view 1 alone iff `a*d < b*c`, i.e. iff the second view's rejections are enriched in
  errors (error odds ratio > 1).

So positive dependence (`ad > bc`) makes the LP estimate conservative *and* makes the second
view worthless as a gate. That is the tension: the same correlation that protects the pool
estimate removes the selection gain.

## Evidence

- Lean 4: `lp_bias` (`ad >= bc -> a*N >= n1*n2`), `lp_bias_strict`, `lp_overestimates`,
  `gate_iff` (`a*N < n1*n2 <-> ad < bc`). Axiom audit: only `propext`, `Classical.choice`,
  `Quot.sound`.
- Rust `cascade-alloc` on the 120 independently labelled LME cases (target = EM correctness):
  - first view = local judge: `a,b,c,d = 13,1,30,0`; determinant -30; gate wrong-rate 30.2%
    vs 31.8% for the local judge alone; bootstrap P(admit) = 0.648.
  - first view = independent judge: `a,b,c,d = 13,16,30,0`; determinant -480; gate 30.2% vs
    49.2% alone; bootstrap P(admit) = 1.000.
- Both tables have `ad - bc < 0`, so in both orders the gate is worth adding and the LP
  estimate would be optimistic. The independent judge is the much better *gate* because its
  own precision is much worse (49.2% wrong) while the intersection stays at 30.2%.

## Falsifiable predictions

1. On any judge pair, the sign of `ad-bc` predicts whether gating helps. The 120-case sample
   gives a weak test for the local-first order (P = 0.648), so the prediction is that at 500
   cases with similar rates the same sign is significant.
2. If a pool's two views are positively dependent (`ad >= bc`), adding a third view as a
   *gate* will not improve precision unless the third view's cost is much lower. This follows
   from the admission reading, not from the pool reading.
3. The observed odds ratio should be stable across question types. If it flips sign between
   types, the gate decision must be made per type, not globally.

## Expected effects on Rebar

- LME: small EM gain (0.2-0.6) from gating the judge, large reduction in false accepts
  (30.2% vs 49.2% for the independent judge order) - a precision effect, so it shows up in
  the judge-corrected score before it shows up in EM.
- BFCL: the same rule applies to tool-argument verification, where `a` is a wrong call both
  checks accept.
- Measurement: `ad-bc` is a cheap, auditable statistic for "is this view worth its cost".

## Risks

- `d = 0` in both tables, so the odds ratio is degenerate (0 or infinity) and the bootstrap
  is driven by resampled zeros. 120 cases cannot settle it.
- EM as the correctness target is itself a noisy label (EM under-reports, per the sibling
  finding `07-judge-equivalence-measurement`).
- The identity is exact for a full census; with capture probabilities varying per item the
  table is the population table and the LP reading is about its expectation, not a sample.

## Sources

- https://arxiv.org/abs/2605.29800, https://arxiv.org/abs/2611.00491,
  https://arxiv.org/abs/2612.25443, https://arxiv.org/abs/2609.35677
- Local data: `research/lme_llm_judge/per_case_pass1.csv` (120 rows, independent + local
  labels, EM).
