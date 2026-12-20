# Experiments - interface fidelity and repair

## E1 (MEASURED) Schema size and lexical selection

`/tmp/bfcl_scan/schema.py`: 2.6-2.9 params/function, 511-1412 mean schema chars
(max 2816), gold function lexically present in 91.0-95.0% of items.

## E2 (PROPOSED) Parse-fail audit

Run the existing official driver on each category and count outputs that fail
the evaluator's decoder. Report per category. Decision rule: any non-zero parse
fail rate blocks capability work; the censoring paper shows the same weights can
score 0 or 0.96 depending on the adapter.

## E3 (PROPOSED) Drift stress test

On a fixed local subset, apply semantics-preserving interface changes:
rename parameters, reorder fields, add 1-3 distractor tools, reword
descriptions. Measure score under (a) raw interface, (b) canonicalized
interface, (c) canonicalized + validate/retry. Prediction from
[2610.23342]: distractor tools dominate the drop and retry recovers most of it.
Cost: local CPU runs of the existing harness, no training.

## E4 (PROPOSED) Candidate-set pruning ablation

Measure accuracy as a function of tools shown (all vs top-1 vs top-3 by lexical
score) on `multiple` and live_multiple. Prediction: most of the loss is
distractor-driven, so pruning should be flat or positive while cutting context.
