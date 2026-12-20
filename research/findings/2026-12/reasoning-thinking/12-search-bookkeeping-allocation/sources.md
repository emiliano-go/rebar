# Sources for 12-search-bookkeeping-allocation

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2611.22301 | MCTS Is Counting the Wrong Thing: Learning Exploration Counts for LLM Reasoning | 2026-11-17 | https://arxiv.org/abs/2611.22301 |
| 2610.22858 | Uncertainty-Aware Budget Allocation for Efficient LLM Tree Search | 2026-10-15 | https://arxiv.org/abs/2610.22858 |
| 2612.21581 | Circuit: Counterfactual Influence Routing for Budgeted Language-Model Reasoning | 2026-12-14 | https://arxiv.org/abs/2612.21581 |
| 2612.27736 | Inference Scaling | 2026-12-16 | https://arxiv.org/abs/2612.27736 |
| 2609.01274 | From Base Rollouts to RL Reasoning: A Budgeted Search Perspective | 2026-09-01 | https://arxiv.org/abs/2609.01274 |

## Exact quoted numbers

**2611.22301 LPC-MCTS**
- Abstract: "replacing standard MCTS counts at inference improves average mean@16 accuracy across 5 mathematical benchmarks by 3.79 percentage points on Qwen2.5-7B and 2.71 points on Qwen3-4B."
- Abstract: "Applying LPC-MCTS during both training and inference yields gains of 4.96 and 4.37 points over standard MCTS."
- Abstract: "count fragmentation can impair exploration efficiency, as quantified by increased cumulative regret."

**2610.22858 UAA**
- Abstract: "continuations sampled from a shared intermediate state are largely duplicates and collapse to a few distinct answers ... pairwise cosine similarity exceeding 0.95."
- Abstract: "UAA reduces token usage by up to 90% and latency by up to 9x at comparable accuracy, generalizing across four tree search algorithms and both open- and closed-source LLMs."

**2612.21581 Circuit**
- Abstract: "in a controlled stress test with five expansion slots in twenty-step traces, counterfactual routing recovers 98.6% of pivotal steps versus 38.5% for entropy routing."
- Abstract: "At a 16x token budget, Circuit is best on all four suites and raises macro accuracy over GUARD from 76.5 to 77.5 (paired 95% CI [+0.1,+1.9])."

**2612.27736 Inference Scaling**
- Abstract: "outperforms test-time scaling baselines such as Best-of-N, Beam Search, and Suffix MH in accuracy and compute efficiency, matches or exceeds same-start RL models without weight updates, gains up to 18.3 percentage points on competition math via internal signals alone."

**2609.01274 budgeted search**
- Abstract: "N_Base ~ alpha N_RL^beta ... 3.41 pp (95% CI [2.32, 5.53])."

## Notes on reliability

- 2611.22301's pseudo-count head is trained; only the count swap is inference-only. The 3.79/2.71 numbers are for a fixed policy, which is the clean comparison.
- 2610.22858's 90% token reduction is on tree-search benchmarks with large branching; a 3-step plan has little to save.
- 2612.21581's macro gain of 1 point is small; the routing stress test (98.6% vs 38.5%) is the stronger evidence.
- 2612.27736 was read at abstract level only (no HTML available at scan time).
