# Experiments for 07-loops-refine-not-reason

## Goal
Decide whether added recurrent depth helps Rebar's repair/decoding at 3M, and whether any gain survives unrolling and distillation.

## Design
- Factor: loops `L in {1, 2, 4, 8}` (weight-shared block).
- Factor: exit policy `E in {fixed, validation-saturating, learned}`.
- Fixed: parameter count (loops share weights), training bytes, seeds (>=3).
- Primary: BFCL v3 overall and LME EM (official).
- Secondary: validation BPB, emitted bytes per answer, latency CPU.

## Procedure
1. Train the four loop counts, 3 seeds each, and record accuracy vs loop count at inference (1..8) for each checkpoint.
2. Pick the loop count where validation accuracy saturates; compare against the 1-loop model at matched inference compute (i.e., a taller non-looped model with the same layer evaluations).
3. Distill the best looped model into an unrolled student (one copy per loop), then prune back to the parameter budget.
4. Report accuracy, bytes emitted, and latency for teacher and student.

## Controls and leakage checks
- Same number of layer evaluations for the looped and non-looped comparisons.
- Report both greedy and sampled decoding; the reasoning-length effect appears under sampling.
- Same official harness and prompts for every arm.
- Check that the loop does not simply memorize the training order: shuffle loop supervision.

## Cheap CPU pre-check (feasible now)
A one-layer numpy iterated map cannot test reasoning, so the meaningful cheap check is a measurement on saved
activations: compute the cosine similarity between hidden states at loop t and t+1 on a set of prompts. If
consecutive loops are nearly identical (the refinement regime), extra loops cannot be adding new steps. This
needs a trained looped checkpoint and is therefore a test-plan item, not something runnable in this research
task.

## Expected outcome
Accuracy should rise from 1 to 2 loops and flatten by 4. The unrolled student should match the teacher at
equal layer evaluations (2612.26865), so if Rebar needs loops for accuracy it can ship the student instead.
A null (no gain over the parameter-matched tall model) means loops are not worth the sequential cost at 3M.
