# Sources for 03-cap-the-shortcut

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.21548 | Attention Spoils Recurrence: Reversing Memory Roles in Hybrid Language Models | 2026-12-14 | https://arxiv.org/abs/2612.21548 |
| 2612.20573 | Do Linear Layers Really Remember? Disentangling Recurrent Memory from Softmax Free-Riding in Hybrid LLMs | 2026-12-13 | https://arxiv.org/abs/2612.20573 |
| 2610.10114 | Mechanics of Long-Context Hybrid Models Part 1.1: From Hybrid Attention to Hybrid Position | 2026-10-07 | https://arxiv.org/abs/2610.10114 |

## Exact quoted numbers

**2612.21548**
- Abstract: "On Qwen3.5-4B and 9B, tuning 0.20%-0.38% recurrent and output-head parameters with attention completely frozen lifts W=256 retrieval on 2K-4K tasks from 10.4% to 99.0% (100% at 4K, beyond eight local attention layers) and doubles a four-sink baseline on a LongBench subset (10.49 -> 21.53 F1)."
- Abstract: "locking the local verbatim buffer to W=256 cuts 64K cache memory 36.5x (2097.5 -> 57.5 MiB/seq) for 2.55x batch-scaled H100 decode throughput".
- Abstract: M1 "matches two-pass restricted-attention training in expectation at half the student forward passes."

**2612.20573**
- Results: after FK2R, RULER-8K 73.37 (+8.52 over FLA GDN), RULER-32K 53.76 (+9.62), MMLU 57.40 (+7.31), GSM8K 54.36 (+10.84).
- Abstract: "Under matched distillation, CW-KDN beats baselines at one quarter KV cache while cutting 64K memory and prefill latency below native attention."

**2610.10114**
- Abstract: "We find that SWA hybrids suffer from a Short-Context Learning Trap, Short-Window Weariness, and Long-Window Laziness, and require extended windows to enhance performance in continual long-context pretraining."
- Abstract: "LA hybrids benefit more from long-context continual pretraining, whereas SWA hybrids perform better under length extrapolation."

## Notes on reliability
All evidence is from 1B-9B hybrids. The mechanism (shortcut starves the harder path) is general, but the 10.4 -> 99.0 magnitude depends on a 4B model with 24 recurrent layers. At 3M with 128 bytes of attention the shortcut may already be too weak to matter.
