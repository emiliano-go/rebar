# Experiments

## Hypothesis
Gating retrieval/tool calls on a calibrated evidence-gap score, and checking prefix
executability before emission, raises BFCL v3 multi-turn score without lowering single-turn
accuracy, and reduces retrieval hops on LME.

## Test plan on Rebar
- Datasets: BFCL v3 (all categories; report per category), LME, MultiHop-RAG if
  reachable, and a small multi-hop QA set built from Rebar docs.
- Arms: (a) baseline; (b) +gap controller (retrieve vs think); (c) +typed actions;
  (d) +prefix gate; (e) all; (f) always-retrieve control.
- Metrics: BFCL overall and per category; TER/AUC-PEC/FED on multi-turn; LME EM;
  retrieval calls per question; latency.
- Controls: (f) isolates the controller's value from simply retrieving more;
  identical tool budget across arms.
- Leakage: no BFCL examples in any training data for the controller; split by
  function-call schema family.
- Expected: (d) > (a) on multi-turn; (b) ~ (f) on accuracy but fewer calls.

## Offline measurement (CPU, no model needed)
1. Re-score Rebar's saved BFCL trajectories with the prefix-executability metrics:
   for each emitted call, check schema validity, required args, type correctness,
   referenced-id existence, and state preconditions. This requires only the saved
   traces and the tool schemas - a pure Rust/Python script.
2. Report First-Error Depth and Recovery Rate per category. If most failures are
   first-error at depth 1-2, the prefix gate is the highest-leverage change.

## Small controller-calibration study (CPU)
- Collect logged decisions from LME runs: at each step, `{reasoning_state,
  evidence_state, action_taken, outcome}`.
- Fit a logistic gap classifier to predict "retrieval was necessary" (label from
  counterfactual replay: would THINK have failed?).
- Report AUC and the accuracy/calls tradeoff curve at several thresholds.
- No model training, no GPU; a few thousand logged steps suffice.
