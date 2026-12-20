# Sources for 05-multiturn-tool-rollouts

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.11854 | When the Loop Closes: Diagnosing and Repairing RLVR for Small Tool-Use Agents | 2026-12-07 | https://arxiv.org/abs/2612.11854 |
| 2611.26084 | RL Can Only Reinforce What It Sees Succeed | 2026-11-19 | https://arxiv.org/abs/2611.26084 |
| 2612.28037 | How Much Can Small Language Models Learn on the Job? Notes, Retrieval and LoRA for Tool Use | 2026-12-17 | https://arxiv.org/abs/2612.28037 |

## Exact quoted numbers

**2612.11854 When the Loop Closes**
- Abstract: "no formulation improves over its SFT initialization beyond seed noise"; "the 2B SFT anchor, which completes only 4.3% of evaluation trajectories, reaches 58.7% under multi-turn GRPO (p=4.5x10^-129, n=3 seeds), matching a 4B SFT agent at half the parameters; and grounded finals ... rise in lockstep, 3.7% -> 56.0%."
- Abstract: "48 of 52 points land by step 25"; "the bottleneck is information, not exploration"; "two infrastructure masquerades each moved scores 10-14 points."
- Abstract: "Whether credit is assigned per trajectory or per turn is secondary in this regime (p=.086 ...)."

**2611.26084 RL Can Only Reinforce What It Sees Succeed**
- Abstract: "When the right action is rare, each run either learns it everywhere or not at all, and which runs take off is predicted before training by one count: the expected number of groups of attempts in which the action wins. About 35 such groups give even odds. The count holds for new and repeated problems and for groups of 4 to 256 attempts, and across learning rates, optimizers, GRPO variants and model sizes from 1.3M to 85M parameters."

**2612.28037 SLM on the job**
- Sec. 4.3: "Under teaching, LoRA produced the largest gains on our tasks ... +49.4 points for Llama, +41.6 for Gemma, +36.2 for Qwen3.5 and +29.1 for LFM2.5, and the probe rose by +55.8, +52.7, +34.5 and +38.5."
- Sec. 4.3: "Under judging ... the probe rose significantly for LFM2.5 (+22) and Qwen3.5 (+42.5), while their gains on BFCL multi-turn base (+4.5 and +9) were not significant after correction; pooled over the four multi-turn categories, Qwen3.5's (+6.0) was."
- Sec. 5.1: "its gains reached unseen tasks of the same kind but the official benchmark only in part".

## Notes on reliability
- 2612.11854 is a NeurIPS 2026 workshop paper; the null is well instrumented but comes from one environment and one family.
- 2611.26084's "35 groups" is a predictive law fitted in a synthetic puzzle world; treat it as a heuristic planning number, not a universal constant.
- 2612.28037 uses oracle feedback (perfect judge) - an upper bound, not a deployable recipe.
