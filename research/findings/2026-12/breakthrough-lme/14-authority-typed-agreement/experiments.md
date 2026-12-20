# Experiments

## Prototype: authority-typed tier map

**Purpose.** Test whether adding authority and validity to the agreement gate improves error stratification over agreement alone.

**Design.**

1. On the 120 judged cases, assign each evidence record an authority level from its source role: user turn 4, assistant turn 3, verbatim retrieval 2, extracted fact/claim 1, summary/inferred 0.
2. Assign validity from the session date against the question date and from supersession markers (same slot, later date).
3. For each case compute `min_authority` over the views that support the emitted answer and `validity` of that answer.
4. Compare four stratifiers by likelihood ratio for the independent judge: (a) view agreement alone, (b) agreement + min_authority, (c) agreement + validity, (d) all three.

**Metrics.** Lambda per tier, error rate per tier, share of cases locked.

**Controls.** Shuffled authority labels; a single authority threshold tuned on half the types.

**Leakage.** Authority is read from the source record, never from gold.

**Falsifiable prediction.** Tier (d) separates better than (a): the joint-failure tier with high authority has lower error than the same tier with low authority, and the high-authority agree tier drops below 2%. If authority adds nothing, the views are already segregated by authority and the simpler gate is enough.

## Prototype: stale-value suppression

**Purpose.** Measure the MRP failure in Rebar's knowledge-update block without a model.

**Design.** For the 78 knowledge-update rows, collect dated records per entity. When two records conflict, compare (i) newest-wins, (ii) prior answer, (iii) abstain on conflict. Score against gold and count how often the prior answer equals an older value.

**Metrics.** Accuracy, stale-value rate, abstention rate.

**Falsifiable prediction.** Newest-wins beats the prior answer by >= 10 points and cuts stale values by half. If not, the records are not aligned by entity/slot and the ledger schema must come first.
