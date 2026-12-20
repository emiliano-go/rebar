# Experiments for 03-cap-the-shortcut

## Goal
Test whether withholding the organ (and varying the attention window) during training makes Rebar's small network more robust and a better user of its slow state.

## Design
- Factor: organ dropout `p in {0, 0.1, 0.3, 0.5}` during training (organ spans replaced by an empty mount or a random span of the same length).
- Factor: training window `w in {128 fixed, sampled 32-256}`.
- Fixed: total bytes, optimizer, parameter count, seeds (>=3).
- Primary: LME EM (official) with the organ present, and BFCL v3 overall.
- Secondary: LME EM with the organ withheld at inference; validation BPB; tokens/s.

## Procedure
1. Train the 8 cells (4 dropout x 2 window policies), 3 seeds each.
2. Evaluate each checkpoint in two inference conditions: organ present and organ withheld.
3. Report the 2x2x2 matrix (train condition x inference condition) with per-seed spread.
4. Check that dropout does not simply lower peak accuracy: compare the organ-present cell against p=0.

## Controls and leakage checks
- Random-span replacement must preserve length and position statistics; log the replacement rate.
- Same evaluation items, same decoding, same harness for every cell.
- Report both "best checkpoint" and "final checkpoint" because small-model runs are seed-sensitive.
- Do not tune the evaluation on the withheld-organ condition.

## Cheap CPU pre-check (feasible now)
No training is needed for a first signal: if the network exposes per-layer activations, measure the effective
rank of the slow state and the gradient norm of the slow-path parameters with the organ present vs absent on
a handful of examples. The 2612.21548 result predicts that with the organ present the slow-path gradient is
tiny. This is a forward/backward pass on CPU, a few minutes, no model server. (Not run here: it needs the
Rebar checkpoint and training code, which this research task does not touch.)

## Expected outcome
If the shortcut mechanism applies, organ dropout should raise withheld-organ accuracy with a small or zero
cost when the organ is present, and a sampled training window should beat a fixed 128. A null (dropout hurts
both conditions) would say the 3.08M model is already forced to use its state and the organ, and that the
training recipe should not add noise.
