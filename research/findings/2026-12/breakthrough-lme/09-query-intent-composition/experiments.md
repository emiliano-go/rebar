# Experiments

## Prototype: rule intent router and per-intent error table

**Purpose.** Measure how much of Rebar's error is intent-specific and whether a
rules-only router can identify the intent.

**Design.**

1. Label the 500 saved questions by intent with rules: count, sum, average,
   duration, order, latest-state, compare, list-all, lookup, preference,
   unanswerable. Prefer the operator word (`how many`, `total`, `how long`,
   `first`, `still`, `difference`, `which ... all`, `prefer`) and fall back to
   lookup.
2. Tabulate saved EM and independent judge by intent (the 120 sample covers
   every type but not every intent).
3. For each intent, check whether the `consumer_plan` op that should handle it
   fired (from the saved result's tool/plan fields). Classify each error as
   wrong-intent, right-intent-wrong-op, or right-op-wrong-value.

**Metrics.** Intent distribution; error rate per intent; share of errors in each
class; how often a deterministic op was available but not used.

**Controls.** Shuffled intent labels; per-type error as the baseline.

**Leakage.** Rules read only the question text.

**Falsifiable prediction.** Aggregate intents (count/sum/duration/order) have
higher error than lookup, and a majority of their errors are
right-intent-wrong-value (table construction), not wrong-intent. If wrong-intent
dominates, the router is the first thing to build; if wrong-value dominates, the
aggregate verifier is.

## Prototype: per-intent verifier

**Purpose.** Give each intent one exact post-check instead of a global judge.

**Design.**

- count: re-count rows in the table; check unit and distinctness.
- sum/average: recompute; check units.
- duration: recompute date difference; check inclusive/exclusive convention.
- order/latest: sort the dated rows and check the selected row is the extreme.
- lookup: check the value appears in a cited span and matches the demand type.
- preference: check every positive criterion has a matching clause and no
  negative criterion matches.
- unanswerable: check that no retrieved span states the asked slot.

Run the verifier on saved answers; measure how many wrong answers it catches and
how many correct answers it rejects.

**Metrics.** True/false positive rate of the verifier per intent; net accuracy
if rejected answers route to repair.

**Falsifiable prediction.** The verifier rejects >= 50% of wrong aggregate answers with <= 10% false rejects on correct ones; preference and unanswerable are the hardest to verify and show the weakest separation.
