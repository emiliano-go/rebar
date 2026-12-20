# Experiments for 09-tiny-scale-verdicts

## Goal
Establish Rebar's noise floor so that future ablations are judged against it rather than against a single run.

## Design
- Factor: `nothing` - this is a variance study, not an intervention.
- Conditions: 5 seeds x 2 shapes (Rebar's current shape and a parameter-matched alternative) x 2 evaluation prompts.
- Primary: LME EM/F1 and BFCL overall, per run.
- Secondary: validation BPB.

## Procedure
1. Train the 10 runs with identical data order and recipe.
2. Evaluate each checkpoint with both prompts and with pass@1/pass@8.
3. Report mean, sd, min/max per condition, and the minimum detectable effect at 80% power.
4. Compare the shape effect to the seed effect; if shape > seed, fix the shape before any other ablation.

## Controls and leakage checks
- Same tokenizer, data order and evaluation items.
- No checkpoint selection on the test set.
- Report all runs, not the best.

## Cheap CPU pre-check (feasible now)
If checkpoints already exist, evaluation-only reruns with two prompts cost minutes and directly measure the
prompt component of variance. For a purely statistical check, a bootstrap over per-item correctness from
any one run gives the item-sampling interval, which is a lower bound on the run-to-run interval. (Not run
here; needs the checkpoints and harness.)

## Expected outcome
Seed spread on LME/BFCL is likely several points at 3M. Any proposed improvement smaller than that should
be rejected or re-run with more seeds. If shape effects dominate, the first decision is the architecture
shape, not the organ design.
