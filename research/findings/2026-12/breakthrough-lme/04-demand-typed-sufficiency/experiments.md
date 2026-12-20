# Experiments

## Prototype: demand ledger vs coverage as an error predictor

**Purpose.** Test whether per-demand support predicts answer correctness
better than retrieved-session coverage, on saved Rebar rows.

**Design.**

1. Take the 120 independently judged cases. For each question, derive a typed
   slot list by rule: `when` -> time, `how many/how long/how much` -> count or
   duration, `which/what <noun>` -> entity/attribute, `latest/now/still` ->
   state/version, `prefer/favorite/usually` -> preference criterion,
   `compare/difference` -> relation between two entities.
2. For each slot, mark support from the saved evidence records: a date token
   for time, a numeric token with a unit for count/duration, a named entity for
   entity, two dated values for state, a criterion clause for preference.
3. Compute per-case `slot_support = supported slots / required slots` and
   `missing_slot_type`.
4. Compare the AUC of slot_support, session coverage, and the local judge for
   predicting the independent judge label.

**Metrics.** AUC; error rate at 0 missing slots vs >=1; which slot type most
often blocks a correct answer; abstention rate.

**Controls.** The same rule set applied to shuffled slot labels; coverage on
the same rows.

**Leakage.** Slot rules read only the question text and evidence records, not
gold answers. Tune the rule set on half the types, report on the rest.

**Falsifiable prediction.** Slot support separates better than session coverage
(AUC gap >= .10), and a missing temporal or state slot is the most common
blocker. If slot support is no better than coverage, demands are not the
binding constraint and the influence/repair findings take precedence.

## Prototype: supersession-first answering

**Purpose.** Test the MRP claim in Rebar's knowledge-update block with no model.

**Design.** On the 78 knowledge-update rows: group retrieved records by entity
slot; where two records give different values, pick the one with the later
session date; answer from that value only when the group is singleton after
supersession, otherwise abstain. Compare against the saved answer.

**Metrics.** Accuracy on the 78, stale-value rate (answer equals an older
value), abstention rate.

**Controls.** Same rule without date ordering; same rule with the earliest date.

**Falsifiable prediction.** Date-ordered supersession raises accuracy by >= 10
points over the saved answer and removes most stale values; if it does not, the
records are not entity-aligned and the ledger needs a slot key first.
