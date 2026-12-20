# Experiments

## Hypothesis
A meaningful fraction of Rebar's BFCL failures are evaluator or harness artifacts,
and repeated runs with decomposed metrics give a more stable estimate than a single
overall number.

## Test plan
- Runs: the official BFCL v3 harness, 5-10 repetitions, same model, same tool set.
- Report per category (simple, multiple, parallel, multi-turn, irrelevance,
  live/exec) and overall: mean, min, max, standard deviation.
- Decomposition for multi-turn: tool selection accuracy, argument accuracy,
  prefix executability (schema/type/required/precondition), first-error depth,
  recovery rate, final state match.
- Scorer validation: sample 50 failing and 50 passing traces, hand-label, compute
  false-positive and false-negative rates of the official scorer.
- Controls: identical prompts, temperature 0 where possible, identical tool
  ordering; one run with tools shuffled to test position sensitivity.
- Leakage: check that no BFCL question text or function schema appears in Rebar's
  training data by exact and 8-gram overlap.

## Executed CPU experiments
None yet. The audit script is cheap and needs only saved traces:

1. Parse each saved call sequence.
2. For each call: validate against the JSON schema (types, required, enum), check
   referenced ids exist in the simulated state, check preconditions.
3. Compute PEC (executable prefix curve), FED (depth of first invalid call), TER
   (fraction of fully executable trajectories), RR (recovery after an invalid call).
4. Group by category and compare with the official success label; report the
   confusion matrix.

This requires no model inference and can run on the existing BFCL output files.
