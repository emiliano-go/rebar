# Experiments for 05-latent-reasoning-refines-not-composes

## Goal

Test whether any latent/looped compute is worth keeping on the 3.08M arm, and whether a stop head is a free win.

## Design

- Arm L0: plain decoder (off).
- Arm L1: trained damped mid-window recurrence at K=2,4 (retrofit checkpoint from `research/THINK.md`).
- Arm L2: L1 + a d+1 logistic stop head trained on (step index, hidden state) with labels from the number of steps
  in the reference solution or from answer stability.
- Arm L3: explicit decomposition via the plan layer (the current composed-probe arm).
- Arm L4: L3 + stop head on the plan loop.

Metrics: exact match on the 133-case composed probe; decoder steps and wall time; battery recall/precision;
oov/oov_edit slices; accuracy at matched decoder steps.

## Procedure

1. Reuse the retrofit checkpoint and the 120-row decoder sweep instrument from `research/THINK.md`.
2. Train the stop head on a dev split of traces (minutes on CPU), sweep the threshold on dev.
3. Evaluate L0-L4 on the same held-out rows, paired.
4. For the token-budget question, cap decoder steps and compare accuracy at the cap.

## Controls and leakage

- Same checkpoint for L0/L1/L2; only the think mode and stop head differ.
- Stop-head labels from reference step counts, never from the test answer at inference.
- Held-out rows disjoint from stop-head training.
- Report the copy-bound vs composition-bound slices separately; the oov slice is where latent compute cannot help.
- Paired McNemar, 3 seeds for the stop-head training.

## Cheap CPU pre-check

Recompute the per-step answer-stability curve on the existing 120-row sweep: at which K does the decoded answer stop changing, per row? If the median is 2, a stop head has almost nothing to save; if it is 5 of 8, the head is worth training. This is a read of existing JSON (`research/think_val_retrofit.json`), no model run.

## Expected outcome

L1 should not beat L0 on accuracy (the measured null) and should cost 2-3x latency; L2 should recover most of L0's accuracy at fewer steps. L3 should beat all latent arms on composition. If L3 does not beat L1, the task has moved to a composition-bound regime and recurrence deserves a re-test.
