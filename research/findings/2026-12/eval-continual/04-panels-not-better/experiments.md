# Experiments - Panel vs single judge

## E1 (executed, CPU) - simulate panel aggregation under correlated errors

- Latent item difficulty and latent judge skill; each judge's error correlated with
  shared bias b (sweep correlation rho from 0 to 0.9).
- Compare: single best judge (selected with labels), simple majority of 3/5,
  majority with the best judge retained as tie-breaker, and a labelled-audit
  weighted vote.
- Report balanced accuracy vs rho and vs audit-set size (10, 30, 100, 300).
- Expected result (from 2612.11523): majority wins only at low rho and large audit
  sets; at high rho the single calibrated judge wins.
- Decision rule: adopt a panel only if the audit-set estimate beats the single
  judge with a CI excluding zero.

## E2 (plan) - real judge panel on saved LME outputs

- Two or three judges from different families score the same 300 saved answers.
- Estimate pairwise error correlation and per-judge sensitivity/specificity against
  blinded human labels.
- Compare majority, best single, and audit-weighted aggregation on held-out items.

## E3 (plan) - consensus-stratified reporting

- Stratify items by human agreement (unanimous / contested).
- Report judge agreement with a held-out human within each stratum, plus the
  Human-Ceiling Agreement summary.
- Decision rule (2611.40719): a judge must beat the matched human baseline in every
  stratum it is used on, not only overall.

