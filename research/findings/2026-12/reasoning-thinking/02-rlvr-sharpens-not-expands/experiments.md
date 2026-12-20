# Experiments for 02-rlvr-sharpens-not-expands

## Goal

Decide whether RLVR can add anything at 3.08M parameters, and if so on which slice, before committing any training
budget.

## Design

Stage 0 (measurement, no training):
- pass@k curves (k=1,2,4,8,16,32) on the composed probe, the 400-case BFCL subset and MATH-500-style slices.
- Zero-variance group fraction at group sizes 4 and 8.
- Base-model coverage per failure type (wrong tool, wrong args, missing call, wrong facts, arithmetic).

Stage 1 (only if Stage 0 shows mixed groups):
- Arm SFT: continue SFT on verified traces (finding 10).
- Arm GRPO: standard GRPO with the exact verifier on the same data.
- Arm BDRL: budget-distribution objective (2612.18022).
- Arm SFT+RL: SFT then short RL.
- 5 seeds each, equal rollout budget; evaluate pass@1 and pass@k at k up to the deployed budget and 64.

Metrics: pass@1, pass@64, coverage of each failure type, trace reliability (grounding/coherence/temporal), battery recall/precision, within-run forgetting (accuracy on earlier tasks).

## Procedure

1. Run Stage 0; if pass@16 is within 2 points of pass@1, stop and write "no RL" as the conclusion.
2. If mixed groups exist, run the four arms at equal budget.
3. Checkpoint every 25 steps; evaluate on held-out slices; stop at the first plateau.
4. Report pass@1 and pass@64 for every checkpoint, plus the seed spread, not only the mean.

## Controls and leakage

- Same data, verifier and rollout budget across arms.
- Held-out questions disjoint from SFT traces and from BFCL training items.
- Evaluate the exact verifier's accepted-wrong rate in every arm.
- A no-training control at the same checkpoint.
- If a judge is used, two judges from different families; report sign disagreement.
- Audit any >5-point jump for an infrastructure cause before believing it (2612.11854's 10-14 point masquerades).

## Cheap CPU pre-check

On the tiny arithmetic model from this scan, record per-prompt sample histograms and compute the fraction of
groups with zero reward variance for group sizes 4 and 8. This takes seconds once samples exist and tells whether
a GRPO signal could exist at all at that scale.

## Expected outcome

Stage 0 likely shows pass@16 close to pass@1 on the intent arm and a high zero-variance fraction, which would end
the RL question cheaply. If a mixed-group slice exists (planning or multi-step tool calls), GRPO and BDRL may
improve pass@1 while BDRL better preserves pass@64. A null across arms is the expected result and is worth
recording.
