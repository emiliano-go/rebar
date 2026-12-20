# Experiments - Ranking validity

## E1 (executed, CPU) - gap-stratified agreement vs ranking accuracy

- Simulate BT strengths for 12 items, generate pairwise judge outcomes with
  position noise and a near-copy effect.
- Compute standard proxies (position-bias rate, transitivity-violation rate,
  pairwise agreement) and ranking accuracy (Kendall tau against true order).
- Repeat over 200 seeds; report correlation of each proxy with ranking accuracy,
  overall and within close/far gap strata.
- Expected result (2609.37577): proxy-accuracy correlation is much larger in the
  far-gap stratum; overall proxies are dominated by cheap close pairs.

## E2 (executed, CPU) - strategic nomination simulation

- Fit BT on a clean pool, then insert k copies of a weak "dummy" model and refit.
- Report the change in the target model's rank and BT score.
- Decision rule (2611.14769): any leaderboard that accepts arbitrary model
  submissions must report the effect of cloned or irrelevant entries, or certify
  rank intervals wide enough to absorb it.

## E3 (plan) - adaptive allocation on BFCL

- Model pairwise BFCL comparisons as sequential tests; allocate cases to pairs
  with overlapping intervals; stop when an e-process crosses.
- Report the fraction of the original budget used and the certified ordering.
