# Sources

## 2609.37062 - vSkipper: Translating Dynamic Layer Skipping into LLM Serving Gains (2026-09-29)
https://arxiv.org/abs/2609.37062
- "FlexiDepth skips 8 of Llama-3-8B's 32 layers on average, yet its standard generation loop decodes 14.6-21.0% more slowly than the base model."
- "vSkipper reduces mean end-to-end latency by 36.8% on GSM8K and 13.6% on BBH. Under saturation, it increases request throughput by 11.3% and 7.4%."
- "At batch size 1, routing overhead offsets the saved work. At batch size 8, the batch still traverses the union of its tokens' required layers."

## 2612.10178 - Prefill Does Not Need the Full FFN (2026-12-07)
https://arxiv.org/abs/2612.10178
- "substantial FFN capacity (37.5% to 50% on the evaluated models) can be removed during prefill, even in early Transformer layers."
- "the allocation substantially affects model quality."

## 2609.17008 - FlexEE: Self-Speculative and KV-Compatible Early Exiting for Offloading-Aware LLM Inference (2026-09-15)
https://arxiv.org/abs/2609.17008
- "up to 1.27x/3.16x and 1.25x/2.83x end-to-end speedups on Llama2-7B and Llama3-8B under 0%/50% weight offloading."

## 2612.14972 - CoPE: Correcting Propagated and Coupled Compression Errors for Post-Training LLM Pruning (2026-12-09)
https://arxiv.org/abs/2612.14972
- "reducing perplexity by up to 46% while retaining practical post-training efficiency."

## 2610.07606 - VALSE: Vertical Adaptive Layer Skipping for Efficient Inference in Large Language Models (2026-10-06)
https://arxiv.org/abs/2610.07606
- Proves skip-layer models are "strictly contained in---yet meaningfully approximate---the full-layer function space, with an explicit separating example."
