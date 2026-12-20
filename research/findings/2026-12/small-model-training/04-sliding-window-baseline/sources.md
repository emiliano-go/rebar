# Sources for 04-sliding-window-baseline

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2608.28444 | Sliding-window beats linear attention | 2026-08-28 | https://arxiv.org/abs/2608.28444 |
| 2610.10114 | Mechanics of Long-Context Hybrid Models Part 1.1: From Hybrid Attention to Hybrid Position | 2026-10-07 | https://arxiv.org/abs/2610.10114 |
| 2612.21548 | Attention Spoils Recurrence: Reversing Memory Roles in Hybrid Language Models | 2026-12-14 | https://arxiv.org/abs/2612.21548 |

## Exact quoted numbers

**2608.28444**
- Abstract: "we show that SWA with sinks performs as well or better than most retrofitted Linear Attention models across multiple LLMs and downstream tasks, with the largest gains on long-context and generative tasks. On long-context reasoning tasks (Needle-in-a-Haystack and BABILong), SWA achieves massively higher performance (2 to 10 times higher than linear attention)."
- Results: SWA obtains the best average downstream performance in 9 of 11 cases; 93.2% MMLU recovery and 99.0% average recovery.
- Results: S-NIAH-3 at 4K, SWA recovers 17.2-23% of full attention accuracy vs at most 5.8% for LoLCATs and 0.8% for Liger-GLA; BABILong at 4K, 15% vs 3%.
- Results: "SWA at window-size 64 collapses on GSM8K"; at window 512 it obtains the best average among train-free and linearized methods on every base model.

**2610.10114**
- Abstract: "LA hybrids benefit more from long-context continual pretraining, whereas SWA hybrids perform better under length extrapolation."
- Abstract: "SWA hybrids suffer from a Short-Context Learning Trap, Short-Window Weariness, and Long-Window Laziness".
- Abstract: Sliding-Window Linear Attention achieves "16x training-free length extrapolation while maintaining 100% accuracy on NIAH-SK1 in 64k context length".

**2612.21548**
- Abstract: "capping attention at W=256 collapses distant recall to 3.1%-15.6%".

## Notes on reliability
2608.28444 compares retrofitted models, so "no training" is both its strength and a confound. 2610.10114 is a pretraining study at 376M-3B. Both agree that the window is a strong cheap baseline; neither tests a 3M byte model.
