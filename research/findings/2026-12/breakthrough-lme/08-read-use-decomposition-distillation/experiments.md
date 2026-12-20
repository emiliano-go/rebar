# Experiments

## Prototype: read head on rule labels

**Purpose.** Build a tiny classifier that says whether a span supports a demand
slot, as the first half of the read/use split.

**Design.**

1. From the 120 judged cases, take the saved evidence spans and the demand slots
   derived by the rules in finding 04.
2. Label each (span, slot) pair by a deterministic rule: the span contains a
   value of the slot's type and shares an entity token with the question. Hold
   out 30% of cases.
3. Features: lexical overlap with the slot, value type match, date proximity to
   the question date, section role (user/assistant), span length, session rank.
4. Train logistic regression (numpy or pure Python) and compare with the rule.

**Metrics.** Accuracy/AUC on held-out cases for supports vs silent; calibration;
how often the read head's top span contains the gold answer.

**Controls.** Shuffled labels; type-only baseline.

**Leakage.** Case-level split; features never read gold.

**Falsifiable prediction.** The head beats the rule by >= 5 points AUC and its
top span contains gold in at least 60% of covered cases. If not, the span
representation is too weak and the demand ledger should be built first.

## Prototype: student-centric example ordering

**Purpose.** Test whether examples chosen by Rebar's own learning cost beat
examples chosen by teacher confidence when extending the local judge set.

**Design.** Rank unlabeled cases by two scores: (a) local judge margin
(teacher-confidence proxy), (b) expected student gain: current answer wrong,
answer short, gold-compatible span present, read head confident. Label the top
40 by each and compare the improvement of a simple selector trained on each set
(leave-one-out).

**Metrics.** Accuracy gain per labeled case; how many newly labeled cases are
answer-bearing.

**Falsifiable prediction.** The student-centric set yields a larger selector gain
per label, even though its cases look harder.
