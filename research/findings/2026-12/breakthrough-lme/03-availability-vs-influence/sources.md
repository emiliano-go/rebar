# Sources

1. **2611.11299** - EASE-KV: Diagnosing the Gap Between Memory Availability and Effective Use. 8 Nov 2026. https://arxiv.org/abs/2611.11299
   - Abstract: causal encoding +25.0; allocation 31.2% -> 38.4%; reward contrast 53.0% vs 73.6%.
   - Section 3.3: per-memory bias `b_g(j)` on attention logits, odds scaled by `exp(b_i - b_j)`; evaluated range [-4, 4].
   - Section 1: recency recovers 19.5 of the 20.9-point text-latent gap.
2. **2611.20759** - Instant Weight-Space Consolidation for Long-Term Memory in LLMs (CLAM). 16 Nov 2026. https://arxiv.org/abs/2611.20759
   - Abstract: 2-7B models; +1-45 over agentic baselines, +10-45 over gradient-based parametric methods; 12-15 points when the buffer misses, 4-5 with an oracle buffer; zero generative calls, zero gradient steps, 3-151x less wall-clock.
3. **2604.21360** - Prototype-Based Test-Time Adaptation of Vision-Language Models (PTA). 23 Apr 2026. https://arxiv.org/abs/2604.21360
   - Abstract: CLIP 65.64% -> 69.38% on 10 cross-domain benchmarks at 92% inference speed; cache-based TDA 67.97% at 50% speed.
4. **2609.27688** - Test-Time Adaptation with Query-Dependent Residuals for Visual Document Retrieval (Q-REACT). 23 Sep 2026. https://arxiv.org/abs/2609.27688
   - Abstract: query-side low-rank residual from limited reranker feedback, frozen encoders and page index, eight ViDoRe V3 tasks.
5. **2601.11443** - Predict the Retrieval! Test-Time Adaptation for Retrieval Augmented Generation (TTARAG). 16 Jan 2026. https://arxiv.org/abs/2601.11443
   - Abstract: learns to predict retrieved content so the model adapts to the target domain at inference; gains across six specialized domains.
6. **2608.11922** - LODESTAR. 12 Aug 2026. https://arxiv.org/abs/2608.11922
   - Abstract: lowest-entropy selection F1 .4769 -> .5148; misleading passage drives entropy down; polarizer reads 26.0% vs 30.3%.
