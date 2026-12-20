# Experiments

## Prototype: selective-risk curve for a three-stage cascade

**Purpose.** Measure the coverage/risk trade-off of a deterministic + local-judge cascade before adding a generative stage, using the 120 independently judged cases.

**Design.**

1. T1 = the repo's local judge yes/no (the only calibrated cheap signal available today).
2. T2 = a score from saved features: `f1` threshold, support views (finding 02), coverage, type match. Sweep the T2 threshold.
3. Policy: accept when T1 yes; when T1 no, accept only if T2 score >= t; otherwise route to T3 (unavailable, counted as abstain).
4. Plot selective risk (error among accepted) against coverage for t in a grid.

**Metrics.** Risk at coverage 0.4/0.5/0.6/0.7; T3 volume; AUC of T2 on the T1-no subset.

**Controls.** Random routing at the same T3 volume; T1-only.

**Leakage.** Fit the T2 threshold on half the types, report on the other half.

**Falsifiable prediction.** On the T1-no subset (76 cases, 17 correct), T2 reaches AUC >= .65 and adds >= 5 correct accepts at <= 15% error, i.e. the cascade beats T1-only on risk-coverage. If AUC is near .5, no cheap feature separates the missed correct answers and a generative T3 is unavoidable.

## Prototype: repeated-judge budget allocation

**Purpose.** Decide how many judge repeats to buy per case.

**Design.** Using the flip rate from the coin-flip study (13.6%) as a prior, simulate majority-of-k for k=1..11 and allocate repeats to cases where T2 is uncertain. Compare with spending the same total calls uniformly.

**Metrics.** Accuracy per judge call; unresolved rate.

**Falsifiable prediction.** Allocating repeats to the uncertain band matches uniform-repeat accuracy at half the calls.
