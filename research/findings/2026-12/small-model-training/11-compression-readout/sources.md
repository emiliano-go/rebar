# Sources for 11-compression-readout

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.27951 | What Does Layer Pruning Remove? Answer Format and Knowledge in Depth-Pruned Language Models | 2026-12-17 | https://arxiv.org/abs/2612.27951 |
| 2609.04098 | Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM | 2026-09-03 | https://arxiv.org/abs/2609.04098 |
| 2611.19913 | The Vocabulary Tax: Safely Trimming Unused Tokens from LLMs for On-Device Use | 2026-11-15 | https://arxiv.org/abs/2611.19913 |
| 2611.34051 | KDA+: Understanding and Mitigating Recurrent State Instability | 2026-11-25 | https://arxiv.org/abs/2611.34051 |

## Exact quoted numbers

**2612.27951**
- Abstract: "Removing blocks centered between 53% and 76% of the depth drives the letter format to chance, while a linear probe still recovers the correct answer from the representations of the options at the original level, and fine-tuning on 2,000 non-MMLU questions restores 81% to 88% of the original letter accuracy."
- Abstract: "Ablating 32 final-layer heads ... reduces letter accuracy by up to 34 percentage points without changing cloze accuracy, and probe accuracy predicts which models recover the format (rho=0.80)."

**2609.04098**
- Abstract: "Across perplexity at 4K/32K, MMLU-Pro, GSM8K, AIME'25, GPQA-Diamond, LiveCodeBench, and RULER retrieval to 64K, Minima matches BF16 within seed noise ... while being the smallest (17.5 GiB) and fastest-prefill of the recipes we compare."
- Abstract: "the supposedly fragile gate projections are the least sensitive - their softplus/exponential and sigmoid parameterizations compress a GEMM error to a output error".
- Abstract: "the delta-rule recurrence bounds injected quantization noise at a flat plateau over 32K tokens and forgets a state impulse within hundreds of steps".
- Abstract: "calibrated FP8 KV-cache scales are performance-free and recover 83% of the quantized model's long-context penalty".

**2611.19913**
- Abstract/Introduction: "The tax is regressive: the median falls from 4.4% of model bytes below 0.5B parameters to 2.1% above 8B".
- Census: 90th percentile below 0.5B is 22.1%.
- Contributions: "corpus trimming leaves a median of 828 kept rows (5.0%) unreachable, and the real share of new text that is split differently is a median 1.9 times the nominal share".
- Contributions: certificate error "4.5-6.6%, against 23-27% for hold-out and cross-validation".

**2611.34051**
- Abstract: "boosts the 128K average RULER score by 6.80 points in the recurrent setting and average accuracy across nine downstream tasks by 0.62 points in the hybrid setting."

## Notes on reliability
Each claim comes from a different model family and scale; only the pruning study directly dissociates "information" from "format". The quantization and vocabulary numbers are single-paper results but internally well controlled.
