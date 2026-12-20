# Experiments for 13-head-embedding-geometry

## Goal
Measure whether small head-geometry changes (L2 normalization, learned temperature, embedding-conditioned bias, tied embeddings) improve Rebar at near-zero parameter cost.

## Design
- Factor `norm in {none, L2}`.
- Factor `temperature in {fixed 1, learned}`.
- Factor `bias in {none, embedding-conditioned MLP}`.
- Factor `tie in {tied, untied}`.
- 2^4 = 16 arms, seeds >=3, fixed everything else. Metrics: validation BPB, LME EM, BFCL overall.

## Procedure
1. Train all 16 arms on the same data order with the same budget.
2. Report main effects (average over the other factors) rather than best-cell cherry-picking.
3. Repeat the top-2 and baseline with 5 seeds to confirm.

## Controls and leakage checks
- Parameter count matched within 0.1% across arms (pad with a dummy projection if needed).
- Same evaluation byte range and left context.
- Report per-seed spread; a 0.5-point difference is likely noise.

## Cheap CPU pre-check (feasible now)
Fit a softmax classifier on fixed random features with and without L2 normalization + temperature, and measure calibration (ECE) and tail-class accuracy. Command sketch:
`python3 head_geometry.py --features 512 --classes 256 --tail-frac 0.2`.
This estimates whether normalization/temperature help tail classes before training a full model.

## Expected outcome
L2 + learned temperature should help calibration and tail bytes slightly; embedding-conditioned bias is the most likely to matter if it ties the input and output spaces. Tying may help at 3.08M by saving parameters.
