# Sources for 02-attention-store-recurrence-computer

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.20573 | Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs | 2026-12-13 | https://arxiv.org/abs/2612.20573 |
| 2612.21548 | Attention Spoils Recurrence: Reversing Memory Roles in Hybrid Language Models | 2026-12-14 | https://arxiv.org/abs/2612.21548 |
| 2612.23920 | Compute, Commit, Retrieve: How Recurrent Computation Reaches Attention Memory in Hybrid Language Models | 2026-12-15 | https://arxiv.org/abs/2612.23920 |

## Exact quoted numbers

**2612.20573**
- Abstract: "every model drops to zero standalone exact recall when softmax prefix caches are masked despite strong intact-cache accuracy".
- Abstract: "After FK2R, CW-KDN unlocks 85.2% 16-fact recall and 87.5% prefix with 75.0% 7-digit 8K RULER transfer while lifting perplexity, MMLU, and GSM8K."
- Results: RULER-8K 73.37 (+8.52 over FLA GDN), RULER-32K 53.76 (+9.62), MMLU 57.40 (+7.31), GSM8K 54.36 (+10.84).
- Probe section: post-FK2R Query-Local leading-digit probe 62.5%-70.3% at Layer 24; pre-FK2R at chance.

**2612.21548**
- Abstract: "recurrent keys collapse into roughly 4 effective dimensions out of 128, 767/768 heads on 4B fail a modeled retention screen, and capping attention at W=256 collapses distant recall to 3.1%-15.6%".
- Abstract: "Swapping only the 24 recurrent state matrices between paired 600-token prompts flips the answer to the donor in 100% of cases on both 4B (32/32) and 9B (24/24)."
- Theorem 3: exact attention copying drives recurrent gradients exponentially to zero.

**2612.23920**
- Abstract: "swapping the final state flips none of the answers. However, replacing recurrent-block contributions during prefill flips all of them."
- Abstract: "Keeping only KV* preserves 70-93% of the prefill shift in answer margin, whereas keeping only S* flips no answer."
- Results: installing modified value vectors at the evidence token in the deepest four attention layers recovers roughly as much as keys+values; keys alone recover none (-0.14 to 0.02).
- Results: overwriting KV entries of an edited SQuAD name and its next token recovers 84-93% of edited answers while recomputing four tokens instead of about 100.

## Notes on reliability
All three use pretrained hybrids far above Rebar's scale. The interventions are causal and the conclusions agree, which is stronger than any single correlation; the exact layer indices are not transferable.
