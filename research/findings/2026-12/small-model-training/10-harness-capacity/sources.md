# Sources for 10-harness-capacity

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.27703 | Harness engineering as a capacity substitute for small language models on commodity hardware | 2026-12-15 | https://arxiv.org/abs/2612.27703 |
| 2612.28930 | Accuracy within a Millisecond: Hybrid Memory-Based and Neural Next-Token Prediction on One CPU Core | 2026-12-17 | https://arxiv.org/abs/2612.28930 |
| 2608.20210 | Daedalus-150M: A Convolution-Attention Hybrid Designed for CPU Inference | 2026-08-20 | https://arxiv.org/abs/2608.20210 |

## Exact quoted numbers

**2612.27703**
- Abstract: "Moving from raw text-to-SQL to the full harness raises accuracy from 17-37% to 75-85% for models of 0.8-2B parameters, whereas the gain shrinks to 16-17 points at 3-4B; a harnessed 1B model is more accurate than a raw 4B model at about a quarter of its latency."
- Results: Qwen3.5-0.8B 20.3% -> 75.4%; Llama-3.2-1B 16.9% -> 82.2%; Qwen3.5-2B 37.3% -> 84.7%.
- Abstract: "Deterministic temporal grounding alone lifts relative-date questions to 100%, richer context by itself increases hallucination, and once computation is deterministic the residual errors concentrate on intent selection, where a one-line interface repair removes them."

**2612.28930**
- Abstract: "the hybrid predicts the next token with an accuracy of 0.333 at 0.76 ms and 48 mJ per token. The same transformer run as a plain language model reaches 0.251 at 1.19 ms and 74 mJ; a model five times its size reaches 0.295 at 7.8 ms."
- Abstract: "The gain does not carry over to benchmarks of grammatical knowledge or text inference, where the hybrid follows its encoder."

**2608.20210**
- Abstract: "Trained from scratch on 59.9 B tokens, the model scores 47.31 on a five-task benchmark against a bar of 42.20 that was fixed before training began."
- Abstract: "The hybrid won the chosen quality metric by 0.81%, matched it on downstream tasks, produced a 6.3% smaller 4-bit file, and decoded 1.76 faster at 2048 tokens of context".
- Abstract: "A simple bandwidth calculation predicts only 1.17, so memory volume alone does not explain the gap."

## Notes on reliability
2612.27703 is a controlled ablation but on a synthetic warehouse schema with programmatic gold answers; its absolute numbers are optimistic for open-ended settings. 2612.28930 is a single-core timing study on one dataset. 2608.20210 is a model report with a pre-registered bar, which is good practice, but one model family and one training run.
