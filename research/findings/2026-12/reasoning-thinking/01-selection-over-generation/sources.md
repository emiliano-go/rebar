# Sources for 01-selection-over-generation

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2611.38395 | Verification Beats Voting, If the Verifier Is Stronger | 2026-11-27 | https://arxiv.org/abs/2611.38395 |
| 2612.08857 | First-to-Repeat Sampling (F2R): Adaptive Majority Voting at a Fraction of the Cost | 2026-12-05 | https://arxiv.org/abs/2612.08857 |
| 2612.29194 | When can repeated queries dominate a single query? | 2026-12-17 | https://arxiv.org/abs/2612.29194 |
| 2612.10487 | Where Should the Next Sample Go? A Marginal-Gain Policy for Budgeted Self-Consistency | 2026-12-07 | https://arxiv.org/abs/2612.10487 |
| 2612.13423 | Sample Frequencies Are Not Probabilities: Label-Free Thresholds for Set-Valued Self-Consistency | 2026-12-08 | https://arxiv.org/abs/2612.13423 |
| 2612.27736 | Inference Scaling | 2026-12-16 | https://arxiv.org/abs/2612.27736 |
| 2612.19439 | One Model, Two Verdicts: When GRPO Sharpens and When It Expands | 2026-12-15 | https://arxiv.org/abs/2612.19439 |
| 2612.18022 | Budget-Distribution Reinforcement Learning (BDRL) | 2026-12-11 | https://arxiv.org/abs/2612.18022 |

## Exact quoted numbers

**2612.08857 F2R**
- Abstract: "F2R stops after 2.64 rollouts and recovers 79.5% of majority voting's improvement over pass@1, at 4% of its cost. Majority voting given three rollouts, slightly more compute, captures only 48%."
- Abstract: "parity with 64-vote majority voting is reached at m=5, using 11% of its rollouts."
- Abstract: "median question producing only one or two distinct answers across 64 rollouts."

**2612.29194 repeated queries**
- Abstract: "separate majority votes can amplify its errors and underperform a single query per question."
- Abstract: "a procedure dominates the baseline if and only if its expected predictions scale the unknown response means by a common factor of at least one."
- Abstract: "no dominating procedure can improve on the baseline for B <= 2n, while strict improvement first becomes possible at B = 2n+1."
- Abstract: "a closed-form randomized aggregation rule that uniformly maximizes expected average accuracy among all dominating procedures."

**2612.10487 marginal gain**
- Abstract: "the policy reaches matched accuracy with 29.8% fewer tokens than uniform sampling and, on average, 12.7% to 24.9% fewer than five adaptive baselines."
- Abstract: "a predictor with lower squared error can be a strictly worse allocator ... the ten-feature predictor needs more tokens at 20 of 24 transfer targets."
- Abstract: "Updating vote information reduces the tokens needed to reach the same accuracy by 22.0% on MATH and 22.9% on DeepMath."

**2612.13423 set-valued SC**
- Abstract: "Across 246 model-dataset cells ... the F1-optimal threshold lies below one half in 192."
- Abstract: "theta_self ... beats a grid search on ten labeled examples (+0.013 F1, interval above zero)."
- Abstract: "theta_rho beats grid search on our grid (+0.017) and on six real-world tasks (+0.009)."
- Abstract: "precision rises in all 89 cells."

**2612.27736 Inference Scaling**
- Abstract: "outperforms test-time scaling baselines such as Best-of-N, Beam Search, and Suffix MH in accuracy and compute efficiency, matches or exceeds same-start RL models without weight updates, gains up to 18.3 percentage points on competition math via internal signals alone."

**2612.19439 two verdicts**
- Abstract: "GRPO collapses onto one answer per problem: pass@1 rises from 0.025 to 0.117 and the base is certified ahead from k=18 on."
- Abstract: "the same recipe lifts the whole curve (pass@1 from 0.166 to 0.422; pass@1024 from 0.743 to 0.862)."
- Abstract: "In both formats, what changes is how a sample is spent."

**2612.18022 BDRL**
- Abstract: "GRPO raises pass@1 from 4.0% to 9.4% but lowers pass@4096 from 65.0% to 55.0%, whereas BDRL-K8 reaches a similar pass@1 (9.6%) while raising pass@4096 to 83.0%."

## Notes on reliability

- F2R's cost accounting assumes a fixed per-rollout cost and does not include verification; with a verifier the
  economics change in its favour, not against.
- 2612.29194 is a worst-case binary-prediction theory; its dominating rules are randomized and require the
  number of questions n > 2.
- 2612.10487's allocation experiment is offline over answer pools, not a live serving system.
