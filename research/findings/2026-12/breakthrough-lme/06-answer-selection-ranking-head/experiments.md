# Experiments

## Prototype: five-feature listwise selector

**Purpose.** Test whether a tiny ranker over Rebar's existing features beats the
local judge's yes/no, without a new model.

**Design.**

1. Rows: the 120 independently judged cases (extend to 500 with local judge
   labels for stability checks only).
2. Candidate set per row: the emitted answer plus the distinct fused candidate
   values.
3. Features per candidate: source-agreement count; type match to question
   demand; verified flag; normalized retrieval score; evidence grounding
   (candidate in cited span); conflict flag (another record gives a different
   value for the same slot); answer length in tokens.
4. Model: logistic regression or a hand-weighted sum fit with leave-one-type-out
   cross-validation. For listwise use, softmax over candidates and pick the argmax.
5. Baselines: emitted answer; local judge; first non-empty candidate; highest
   score candidate.

**Metrics.** Top-1 accuracy against the independent judge; precision/recall of
the yes class; per-type breakdown; calibration (Brier).

**Controls.** Shuffled features; a one-feature model (judge only); the same
ranker on rows where no candidate contains gold.

**Leakage.** Type-level folds; no row-level tuning; candidate features never
read gold.

**Falsifiable prediction.** The ranker beats the local judge's accuracy by at
least 3 points at equal or better precision, with the gain in the judge-no but
answer-bearing cases. If the gain appears only where a candidate contains gold,
then selection is supply-bound and the aggregate/repair findings are the real
lever.

## Diagnostic: where does the pool lose the answer?

**Purpose.** Separate supply failure from selection failure.

**Design.** For each wrong row, check in order: (a) is gold a substring of any
candidate value? (b) is gold in any cited evidence span? (c) is gold in any
retrieved session text? Classify as selection / grounding / retrieval failure.

**Metrics.** Share of wrong rows in each class, by type.

**Falsifiable prediction.** Multi-session and temporal rows are majority
retrieval/grounding failures, while single-session rows are majority selection
failures; if so, the two blocks need different organs.
