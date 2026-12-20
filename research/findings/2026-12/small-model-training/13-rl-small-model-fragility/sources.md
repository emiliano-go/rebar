# Sources for 13-rl-small-model-fragility

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.04560 | What Standard Evaluation Misses in Small-Model RLVR: Evidence from 30 Countdown Training Runs | 2026-12-02 | https://arxiv.org/abs/2612.04560 |
| 2607.02869 | Reward Granularity in RLVR: Comparing Process and Outcome Reward Structures for Mathematical Reasoning in Small Language Models | 2026-07-03 | https://arxiv.org/abs/2607.02869 |
| 2604.06298 | Limits of Difficulty Scaling: Hard Samples Yield Diminishing Returns in GRPO-Tuned SLMs | 2026-04-07 | https://arxiv.org/abs/2604.06298 |
| 2612.11363 | Successful Trajectories Are Not Enough: Understanding Model-Dependent RL in Compositional Reasoning | 2026-12-07 | https://arxiv.org/abs/2612.11363 |

## Exact quoted numbers

**2612.04560**
- Abstract: "Mean Countdown accuracy rose from below 5% before training to 36.9-40.4%, but runs of one method differed by up to 52 points."
- Abstract: "Eighteen runs shortened their responses early and averaged 26 points below the others."
- Abstract: "Large strict GSM8K gains mainly reflected formatting: flexible accuracy did not rise, and a format instruction alone produced a similar strict gain in the base model."
- Abstract: "22 of 30 checkpoints solved fewer MATH-500 problems within 64 attempts than the base model in any of five sampling runs."

**2607.02869**
- Abstract: "Process-only supervision achieves 63.73% test accuracy versus 53.75% for outcome-only, a nearly 10-percentage point gap".
- Results: Process (0.9) + Outcome (0.1) is the best hybrid at 61.10%; lambda=0.1 underperforms pure outcome.
- Limitations: single training runs, no variance estimates or confidence intervals.

**2604.06298**
- Abstract: "As problem difficulty increases, accuracy plateaus, revealing a capacity boundary: GRPO primarily reshapes output preferences without reliably improving hardest-tier solving."
- Abstract: "training GRPO only on lower-difficulty problems matches full-dataset accuracy across difficulty tiers while using only ~45% training steps".
- Results: GSM8K-trained GRPO on MATH numeric subset: 44.6 vs 39.4/39.0 at 1.5B, 54.1 vs 50.4/51.2 at 3B; 0.5B 16.3 vs 22.1/20.2.

**2612.11363**
- Abstract: "Mistral-Small-24B gains 28.57 percentage points through RL, outperforming Qwen2.5-32B and Qwen3-30B-A3B, which gain only 3.40 and 2.13 points."
- Results: mixed-reward group share Qwen2.5 62.08%, Qwen3 63.33%, Mistral 52.92%.
- Results: structured CoT supervision raises OOD accuracy by 20.06% (Qwen2.5) and 13.69% (Qwen3) but adds only modest subsequent RL gains.

## Notes on reliability
2612.04560 is the strongest evidence (10 seeds per method, multiple controls). 2607.02869 is explicitly single-seed. 2604.06298 uses LoRA and one dataset pair. 2612.11363 is a multi-model comparison on one synthetic-style benchmark. The convergence is on "measure variance and format controls", not on a specific recipe.
