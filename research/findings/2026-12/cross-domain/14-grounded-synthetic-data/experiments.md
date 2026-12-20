# Experiments

## Hypothesis
Search records from Rebar's deterministic organs, filtered by re-execution and
selected for novelty, improve BFCL tool-use accuracy more than unfiltered
self-generated traces or final-answer-only distillation.

## Test plan on Rebar
- Environments: JSON/schema validation, arithmetic/unit conversion, file search,
  and a small graph-query tool. Split by environment: train on 3, hold out 1.
- Data arms: (a) none; (b) final answers only; (c) traces without alternatives;
  (d) traces with alternatives and values (SPSD format); (e) (d) + novelty
  selection; (f) (e) + unanimous deterministic re-execution filter.
- Metrics: BFCL per category, held-out-environment success, trace validity
  (re-executes correctly), and dataset diversity (unique states / total).
- Controls: equal number of accepted traces across arms; same base model and
  training steps.
- Leakage: hold out entire environments and all their templates; deduplicate
  against BFCL.
- Expected: (f) > (e) > (d) > (b), with (c) possibly below (b) if invalid steps
  are imitated.

## Executed CPU experiments
None yet. Feasible prototype (CPU, under an hour):
1. Implement 3 toy environments with a brute-force solver.
2. Generate 2,000 search records (state, best action, alternatives, value).
3. Render to text in three formats (answer-only, trace, trace+alternatives).
4. Train a tiny char model (or count-based imitation) to predict actions and
   measure held-out action accuracy per format.
This isolates data format from model scale.
