# Experiments for 09-kd-seed-stability

## Goal
Establish Rebar's distillation noise floor and pick a collapse-resistant KD variant.

## Design
- Variants: ce_only, ce+kd (full KL), progressive_kd (KD after N steps), rank_kd (ordering only),
  kd with intermediate-layer targets (from finding 08).
- Seeds: 5 per variant (minimum 3).
- Metrics: LME EM, BFCL overall, plus a "commitment rate" (fraction of outputs that contain a parseable answer/tool call) to catch truncation collapse.

## Procedure
1. Run ce_only with 5 seeds; compute per-seed std -> the noise floor.
2. Run each KD variant with the same data order per seed pair (common random numbers where possible).
3. Report per-seed dots, mean, std, and min - not just mean.
4. Flag bimodality: if seeds split into two clusters separated by >10 points, report it explicitly.

## Controls and leakage checks
- Same tokenizer/data/eval for all variants.
- No eval data in KD prompts.
- Commitment rate computed by the same parser used for scoring (so silent truncation is visible).
- Re-test any cross-split gain within-split.

## Cheap CPU pre-check (feasible now)
Simulate bimodal KD on a toy 2-layer MLP with a random teacher and varying KL weight/onset: run 20
seeds per setting and measure the fraction of collapsed runs. Command sketch:
`python3 kd_bimodality.py --seeds 20 --kl-onset 0,2,5 --temperature 1,2,4`.
This estimates whether delayed onset removes collapse in a controlled setting and how many seeds are
needed to see it.

## Expected outcome
If the paper transfers, full-KL KD will show at least one collapsed seed out of 5 while progressive/rank
will not. If Rebar shows no collapse, the noise floor still tells you how big a gain must be to believe.
