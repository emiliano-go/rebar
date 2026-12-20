# Experiments - 07 multi-call completeness and step fusion

## E1 (CPU-only, run now): observation-dependency fusion on random plans
Script (`/tmp/tcscan/exp_odfuse2.py`): 500 random plans of 6 ops, dependency p=0.35, each dependency either PIPE (pass blind) or INSPECT (must observe). Modes: vanilla (one op per step), fuse_all, odfuse (fuse while no INSPECT dependency is produced inside the step).

```
python3 /tmp/tcscan/exp_odfuse2.py
```

Result (2026-12-19):

```
N=500 plans, 6 ops, dep p=0.35, inspect p=0.5
  vanilla   steps= 6.00  unsafe_inspect_executions= 0.00
  fuse_all  steps= 1.00  unsafe_inspect_executions= 2.61
  odfuse    steps= 2.49  unsafe_inspect_executions= 0.00
```

Interpretation: dependency-guided fusion removes **58%** of steps with zero unsafe executions, while fuse-all removes 83% of steps at the cost of 2.61 unobserved-evidence decisions per plan. This reproduces the paper's qualitative trade-off in an abstract model, and shows why the rule must default to "dependent" when unsure.

## E2 (CPU-only, feasible now): required-call multiset from grammar
Extend Rebar's grammar tests with 100 utterances labelled by the required (tool, action) multiset (conjunctions, comparisons, multi-field edits, negations, "and then" sequences). Implement a pure-Python `required_calls()` and score exact-set precision/recall against labels. Pass: recall 100% on the labelled set, precision >=95%; every miss must produce a named reason rather than a silent end-of-turn.

## E3 (harness, needs Rebar model): four-arm multi-call ablation
Arms: (a) baseline, (b) required-set completeness, (c) + observation-dependency fusion, (d) + loop guard and repair step.
Datasets: BFCL v3 parallel, parallel_multiple, multi-turn (all four), live parallel.
Metrics: official AST accuracy per category, calls/turn, redundant calls, loop-terminated tasks, tokens/task.
Controls: same cases and decoding; cap calls at the reference count + 1 to keep completeness from inflating calls; paired bootstrap.
Prediction: (b) moves parallel from 0 to ~30-40; (c) adds step/cost savings rather than accuracy; (d) mainly moves multi-turn.

## E4 (analysis): redundant-call audit
On saved multi-turn logs, count repeated identical (tool, args) calls and reloads of unchanged state. Baseline from 2612.11854 suggests this can be 70% of invocations in small models. Metric: redundant share; target: <10% after loop guard.
