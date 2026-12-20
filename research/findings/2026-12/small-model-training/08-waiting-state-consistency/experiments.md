# Experiments for 08-waiting-state-consistency

## Goal
Test whether a waiting-state consistency loss lets Rebar's iterative repair compose more steps than it was trained on, without deeper labels.

## Design
- Task: synthetic tool-call chains of depth 2-8 (each step fills one slot from a previous step's output).
- Factor: objective `O in {answer CE only, CE + Wait-CS, CE + denoising Wait-CS}`.
- Factor: architecture `A in {plain stack, stack with slot memory + gates}`.
- Fixed: parameter count, training chains (max depth 2), seeds (>=3).
- Primary: exact-match success at depths 3-8 (unseen).
- Secondary: waiting-drift and write-error ratios, accuracy at depth 2 (in-distribution).

## Procedure
1. Train each arm on depth-2 chains only.
2. Evaluate at depths 2-8 and record the depth at which accuracy drops to chance.
3. Measure waiting drift (distance between a waiting slot's state at loop t and its input embedding) and write error per loop; plot against read tolerance.
4. Ablate the wait term and the denoising term separately.

## Controls and leakage checks
- No depth >2 answers in training or model selection.
- Same data, same order, same parameter count across arms.
- Report per-seed spread; the effect should be enormous (chance vs near-perfect) if it transfers.
- Check that the model cannot solve the task by copying the last step.

## Cheap CPU pre-check (feasible now)
A numpy analogue: a shared random affine block applied repeatedly to a state vector representing a queue
of pending operations, with Gaussian noise per loop. Measure the drift of pending entries with and
without a projection that resets waiting entries to their input embedding. This reproduces the
"waiting drift" mechanism (drift grows with loops; reset bounds it) in a few dozen lines, without any
training. (The training claim itself needs the real model.)

## Expected outcome
Wait-CS should extend the depth at which Rebar's repair succeeds; plain CE should collapse one or two
steps past the training depth. If no arm extrapolates, the task's waiting semantics are not clean enough
and the objective should be redesigned before adding loops.
