# Sources for 02-rlvr-sharpens-not-expands

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.19439 | One Model, Two Verdicts: When GRPO Sharpens and When It Expands | 2026-12-15 | https://arxiv.org/abs/2612.19439 |
| 2612.18022 | Budget-Distribution Reinforcement Learning (BDRL) | 2026-12-11 | https://arxiv.org/abs/2612.18022 |
| 2609.01274 | From Base Rollouts to RL Reasoning: A Budgeted Search Perspective | 2026-09-01 | https://arxiv.org/abs/2609.01274 |
| 2612.11691 | What Verified RL Cannot See | 2026-12-14 | https://arxiv.org/abs/2612.11691 |
| 2612.11854 | When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents | 2026-12-07 | https://arxiv.org/abs/2612.11854 |
| 2612.04560 | What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs | 2026-12-02 | https://arxiv.org/abs/2612.04560 |
| 2612.28864 | APEX: Accuracy Projection from Verifier-Labeled Experience for Offline RLVR | 2026-12-17 | https://arxiv.org/abs/2612.28864 |
| 2612.11064 | Beyond Chance: Measuring and Reducing Within-Task Forgetting in RLVR | 2026-12-07 | https://arxiv.org/abs/2612.11064 |
| 2612.22800 | Does PROF Fix What It Claims? | 2026-12-14 | https://arxiv.org/abs/2612.22800 |

## Exact quoted numbers

**2609.01274 Budgeted search**
- Abstract: "the pass@k recovery path follows a Budgeted Operating-Point Transition Rule (BOPTR), N_Base ~ alpha N_RL^beta, with benchmark-conditioned exponents."
- Abstract: "On Qwen2.5-7B, BOPTR gives the lowest transfer error among the non-oracle rules we test, 3.41 pp (95% CI [2.32, 5.53]); a three-seed replication gives 3.07 +/- 0.39 pp."
- Abstract: "much of the measured RL gain corresponds to a change in sampling efficiency, toward operating points the base model can already reach under search."

**2612.11691 What Verified RL Cannot See**
- Abstract: "A group-relative learner takes no gradient from a training prompt's reward until a group of the prompt's rollouts is mixed."
- Abstract: "an answer of probability p that other prompts do not move takes of order 1/p visits to recover, against log(1/p) for imitation."
- Abstract: "after distillation on wrong demonstrations, RL on true answers leaves the student 12.4 points behind a randomized control on those prompts (three seeds) and 7.1 to 12.7 points below the base model where the base model always solved them."

**2612.04560 Small-model RLVR**
- Abstract: "Mean Countdown accuracy rose from below 5% before training to 36.9-40.4%, but runs of one method differed by up to 52 points."
- Abstract: "Eighteen runs shortened their responses early and averaged 26 points below the others."
- Abstract: "22 of 30 checkpoints solved fewer MATH-500 problems within 64 attempts than the base model in any of five sampling runs."
- Abstract: "Large strict GSM8K gains mainly reflected formatting: flexible accuracy did not rise, and a format instruction alone produced a similar strict gain in the base model."

**2612.11064 Within-task forgetting**
- Abstract: "forgetting grows in proportion to the update-noise variance."
- Abstract: "holding the policy close to its plateau weights reduces forgetting but reduces further learning just as much."
- Abstract: "AGN removes two thirds of the forgetting on Qwen3-0.6B and achieves 2.4 points higher accuracy on the validation set under Dr. GRPO."

**2612.18022 BDRL**
- Abstract: "GRPO improves pass@1 in all nine mathematics pairs but solves fewer problems than the starting model at the largest evaluated budget."

## Notes on reliability

- 2612.19439 uses one model (Qwen3-0.6B), one task (Countdown) and one GRPO recipe; the contrast is between two
  output formats, not two algorithms.
- 2609.01274's recovery rule is descriptive of a recipe and cohort, not a law; the authors say so explicitly.
- 2612.04560's 52-point spread includes different methods and seeds; it is a spread over runs, not a variance
  component decomposition.
