# Experiments

## Protocol (2x2 + intervention)
For one organ O:
- A: baseline model, O absent (matched parameters).
- B: model trained with O, evaluated with O off.
- C: model trained with O, evaluated with O on.
- D: model trained with O, evaluated with O read-only (reads allowed, writes frozen).

Decision table:
- C > B and C > A: real inference contribution -> keep.
- B > A and C ~= B: O acted as a training regularizer/backbone change -> rename it.
- D > B: reads matter more than writes -> cheapen the write path.
- C < B: the organ is harmful at inference -> disable until understood.

## Test plan on Rebar
- Datasets: LME, BFCL v3, held-out validation text.
- Metrics: task accuracy, loss, and the three numbers above with bootstrap CIs.
- Controls: identical training tokens and parameter count for A; same seed set;
  eval prompts fixed.
- Leakage: none introduced by the harness, but the same eval set must not be used
  to tune the off/on decision.
- Sample size: at least 3 seeds, because 3M models are noisy.

## Executed CPU experiments
None. The harness work is implementation, not a paper experiment; it is listed here
because the finding is a measurement rule. A CPU-only smoke test is feasible: train
two tiny (500K-parameter) byte models with a toy memory organ for 10 minutes each
and apply the decision table.
