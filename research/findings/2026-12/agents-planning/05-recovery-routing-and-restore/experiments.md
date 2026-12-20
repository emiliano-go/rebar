# Experiments - 05 recovery routing and restore

## E1 (CPU-only, run now): how often should the agent checkpoint?

Goal: decide the checkpoint interval for Rebar's plan ledger by comparing rollback with in-place reflection.

Model: a 50-step task, 5% error probability per step. After an error, the agent either reflects in place (cost 2 calls, fixes 30% of the time) or rolls back to the last checkpoint (replay cost = half the interval on average, plus one call, fixes 90%). A failed fix leaves the trajectory contaminated, so cost is measured per successful fix, and each checkpoint costs 0.2 calls to store.

```
python3 - <<'PY'
N=50; p_err=0.05; p_fix_roll=0.90; p_fix_reflect=0.30; c_reflect=2.0; c_checkpoint=0.2
for k in (1,2,3,4,8,16,25):
    replay=k/2
    roll_cost=(replay+1)/p_fix_roll
    reflect_cost=c_reflect/p_fix_reflect
    total=N*c_checkpoint/k + N*p_err*min(roll_cost,reflect_cost)
    print(f'k={k:2d} rollback cost/success={roll_cost:5.2f} reflect={reflect_cost:5.2f} total={total:5.2f}')
PY
```

Observed output:

```
k= 1 rollback cost/success= 1.67 reflect= 6.67 total=14.17
k= 2 rollback cost/success= 2.22 reflect= 6.67 total=10.56
k= 3 rollback cost/success= 2.78 reflect= 6.67 total=10.28
k= 4 rollback cost/success= 3.33 reflect= 6.67 total=10.83
k= 8 rollback cost/success= 5.56 reflect= 6.67 total=15.14
k=16 rollback cost/success=10.00 reflect= 6.67 total=17.29
k=25 rollback cost/success=15.00 reflect= 6.67 total=17.07
```

Reading: rollback beats in-place reflection until checkpoints are roughly 8 steps apart; the optimum here is 2-4 steps. Node boundaries in a plan tree are natural checkpoints. The exact optimum moves with the fix probabilities (if reflection fixes 60%, the crossover moves much further out); re-run with the measured local values before fixing a policy.

## E2 (harness, needs Rebar model): recovery-policy ablation

Data: BFCL v3 multi-turn (local 400 first) + a small injected-fault suite built from Rebar's own organ errors.

Arms:
- A0: fixed retry policy (current).
- A1: diagnosis table over `ToolError.kind` + postcondition status, offering one action.
- A2: A1 + checkpoint/restore action.
- A3: A2 + persistent fact ledger across restores.

Metrics: official multi-turn metrics, success after error, repeated-call rate, steps to recovery, recovery cost (calls), false `done` rate.

Predictions: A1 improves repeated-call rate; A2 improves success after error most; A3 reduces cost, not success (it prevents re-derivation). If A2 does not beat A1, the checkpoint state is incomplete (a likely cause: external side effects not captured).

## E3 (analysis, CPU-only): build the diagnosis table from real traces

Take failed multi-turn traces and label (failure kind, best admissible action, outcome). Report the confusion matrix and per-class best action. If the per-class best actions are indistinguishable, the router is not worth building and a single `RestoreCheckpoint` fallback is better. If they differ, the table becomes the organ's spec.

## E4 (analysis): irreversible-action audit

List every tool in Rebar's registry and classify: reversible (pure read), restorable (file write under version control, in-memory state), irreversible (external POST, payment, delete). Recovery by rollback is only admissible for the first two. This audit must exist before any automatic restore.
