# Experiments - 12 first-error localization

## E1 (CPU-only, run now): how much does an outcome score hide?

Goal: quantify why first-error metrics are needed, using only one-step error and recovery rates.

Model: 50 steps, 2% error probability per step, 40% chance that an error is recovered before it matters. A run succeeds if every error is recovered. Compute the probability of no error, the probability of success, and the share of successes that contained at least one (recovered) error.

```
python3 - <<'PY'
N=50; p=0.02; r=0.4
no_err=(1-p)**N
succ=(1-p+p*r)**N
print('P(no error)',round(no_err,3))
print('P(success)',round(succ,3))
print('P(success | >=1 error)',round((succ-no_err)/(1-no_err),3))
print('share of successes that had an error',round((succ-no_err)/succ,3))
PY
```

Observed output:

```
P(no error) 0.364
P(success) 0.547
P(success | >=1 error) 0.287
share of successes that had an error 0.334
```

Reading: the success rate (0.547) is 18 points above the clean-run rate (0.364), so a third of successful runs contained an error that happened to be recovered, and 71% of runs with an error still failed. An outcome-only table cannot distinguish a clean run from a lucky one. With Rebar's 50-step tool tasks, log first-error and recovery separately.

## E2 (harness, needs Rebar model): process-metric suite

Add to every BFCL/LME run:
- first-error rate (any step failing a deterministic check);
- first-error depth (step index / trajectory length);
- self-detection rate (agent notices before the next step);
- recovery rate (error followed by a return to a valid state);
- false `done` rate (node marked done with an unverified postcondition);
- damage rate (side effects on runs scored solved).

These are computable from the harness's own state, no judge needed. Report them beside success.

## E3 (analysis, CPU-only): propagation model on Rebar's execution graph

For each organ, estimate a local error response (how a corrupted input changes its output) from injected faults in tests. Compose along the plan DAG to predict which failures reach the final answer. Validate against observed end-to-end failures. This is REPA with deterministic components, so the response can be measured exactly rather than regressed.

## E4 (harness, needs Rebar model): small verifier vs general judge

Train or prompt a small verifier to locate the first error in a trajectory; compare with a much larger general model as judge on the same 100 traces. Metrics: exact-match location, within-3-steps, and downstream best-of-N selection gain. Prediction from Scout: the small specialised verifier wins on location even when the general model is much larger.
