# Experiments - 11 reflection

## E1 (CPU-only, run now): does reflecting earlier pay?

Goal: decide whether Rebar should reflect before or after an action, given the cost of a check.

Model: 20 steps, 10% error probability per step, an uncaught irreversible error costs 10 units, a check catches 80% of errors. Retrospective reflection runs only after an error and cannot undo it (cost 2 per reflection). Prospective checks run every step: an LLM-based check costs 1 per step, a deterministic organ check costs 0.2.

```
python3 - <<'PY'
N=20; p=0.1; D=10; sens=0.8
errs=N*p
for name,check_cost,undo in (('retrospective (no undo)',2.0,False),('prospective, LLM check',1.0,True),('prospective, deterministic check',0.2,True)):
    total = N*check_cost + (1-sens)*errs*D if undo else errs*check_cost + errs*D
    print(f'{name:32s} expected cost = {total:5.1f}')
PY
```

Observed output:

```
retrospective (no undo)          expected cost =  24.0
prospective, LLM check           expected cost =  24.0
prospective, deterministic check expected cost =   8.0
```

Reading: prospective reflection is not automatically better; with an expensive LLM check it ties retrospective reflection. It wins when the check is cheap. That is exactly the case Rebar can create: postcondition and schema checks are deterministic Rust calls, so the right design is *prospective deterministic checks* plus retrospective model reflection only on the residue.

## E2 (harness, needs Rebar model): reflection-policy ablation

Data: BFCL multi-turn + AgentNoiseBench-style noisy tool feedback if available.

Arms:
- A0: no reflection.
- A1: retrospective free-text reflection after failure (Reflexion-style).
- A2: A1 with an isolated critic (no actor history).
- A3: prospective typed reflection before irreversible actions (plan check).
- A4: A3 + trained `Reflect` action with repair-success reward.

Metrics: official BFCL, repair success, repeated-error rate, calls/case, derailment rate.

Predictions: A1 is the weakest (may repeat the error); A2 > A1; A3 > A1 on irreversible tasks; A4 best if training is available. If A1 is not worse than A0, the tasks are too easy to show the echo-chamber effect.

## E3 (analysis, CPU-only): reflection quality audit

For each reflection in logged traces, label: (a) restates the error, (b) identifies the responsible step, (c) proposes an admissible repair, (d) changes the plan. Report the distribution. MAR's replication predicts most reflections are (a). If so, do not add a reflection loop; add a diagnosis step with the recovery taxonomy from finding 05.

## E4 (analysis): domain-transfer matrix

Collect the domains in which reflection-style training data exists and the domains to which it would be applied. Mark matched vs mismatched pairs. The OPD result (41.5 -> 6.6 tau2) says mismatched transfer is not a small risk; require an evaluation on the target domain before enabling.
