# Sources for 13-head-embedding-geometry

| arXiv ID | Title | Date | URL |
|---|---|---|---|
| 2612.17062 | From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models | 2026-12-10 | https://arxiv.org/abs/2612.17062 |
| 2611.31790 | Byte Patches versus BPE at Matched Data: A Matched-Twin Comparison at 350M Parameters | 2026-11-24 | https://arxiv.org/abs/2611.31790 |
| 2611.19913 | The Vocabulary Tax: Safely Trimming Unused Tokens from LLMs for On-Device Use | 2026-11 | https://arxiv.org/abs/2611.19913 (title/abstract-level scan only) |

## Exact quoted numbers

**2612.17062 IsoLM**
- Abstract: "SLMs with large word-level vocabularies spend 50%-94% of their parameters on randomly initialized token embedding and unembedding matrices (V x d)"; "a 4.77M-parameter IsoLM Pure 2L model outperforms a 4.6x larger Scratch 2L baseline (22.00M params) on overall validation perplexity (5.53 vs. 5.60), top-1 accuracy (58.25% vs. 57.57%), and tail rare-word perplexity (21,440.8 vs. 32,060,876.2, a 1,495x reduction)."; "On WikiText-103 (V = 100k, 40M tokens), Pure IsoLM holds constant 4.77M trainable parameters (16.9x smaller than Scratch 80.44M) while improving top-1 accuracy (32.67% vs. 31.94%) and rare-word perplexity by 75.5x."; "HybridLex32, 16.66M) decisively beats Scratch (43.60M) on WikiText-103 official test (47.14 vs. 54.37 PPL)"; "dynamic zero-shot encoding of unseen words boosts BLiMP 6-suite syntactic accuracy from 54.3% (Scratch) to 70.0% (Pure) and 76.5% (HybridLex32) without retraining."

**2611.31790 Byte patches vs BPE**
- Abstract: "BPE-8K leads overall/text/code/math with relative gaps -5.2%, -4.9%, -9.3%, -6.1%"; "CharBench equal fine-tuning favors LOCAL 64 (53.7% vs 40.0%), fact200 favors BPE-8K (16.5% vs 7.0%)".

## Notes on reliability
- IsoLM is a single-author paper with a strong claim; the top-1 gains are small even when perplexity gains are large, and the tail-PPL comparison depends on the scratch baseline's pathology. Treat the geometry ideas as plausible, the magnitudes as unverified.
- The 350M byte-vs-BPE study explicitly limits itself to one size and one seed.
