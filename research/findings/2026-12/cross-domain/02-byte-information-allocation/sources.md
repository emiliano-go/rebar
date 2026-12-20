# Sources

## 2610.05978 - Byte Language Models: Scaling, Emergent Abstractions, and Information Allocation
- Authors: Jie Wang, Shiwei Luo, Qi Zhang, Yuanbin Wu (ECNU / Fudan).
- Date: arXiv:2610.05978, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.05978
- Exact numbers:
  - Abstract: byte Transformers "consistently outperform subword Transformers as
    model size scales"; "restricting up to 25% of intermediate layers to these local
    representations preserves downstream performance"; speculative decoding "yields
    3.4x more accepted tokens than in subword Transformers".
  - §1: "around 40% relative improvements over subword Transformers on CUTE scores,
    20% on OCRBench".
  - §2.1: TST "averages four consecutive token embeddings and predicts the
    corresponding next four-token bag"; "4x token exposure in this stage ... 1.9x
    total text exposure"; Gated DeltaNet conv width raised from 4 to 16 for bytes.
  - §2.2: byte optima allocate "more (3.2x) source bytes per parameter"; the optimal
    data/parameter proportion is "around 1.5 to 3 times that of subword models";
    "under the same FLOPs budgets, Subword is always better".
  - Table 1: CUTE 69.89 vs 99.19 at 200M, 80.83 vs 99.93 at 3B; OCRBench 27.10 vs
    35.10 at 200M; TextVQA 40.62 vs 45.08.
  - §3.2: compressed interval G=[21,27] is "7 of the model's 28 layers (25%)".
  - §4.1: byte power-law exponent "alpha in [-0.97, -0.91]" vs subword "[-0.8, -0.6]".
  - §2.4: "the 1B Byte MoE achieves lower BPB than the 3B dense Subword model".

## 2610.06387 - Scaling Down the Scaling Laws
- Author: Joe Dwyer (ECPI University).
- Date: arXiv:2610.06387, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.06387
- Quoted: "scaling-law results derived on enterprise-grade infrastructure have not
  been sufficiently tested under constrained compute"; "parameter efficiency lacks
  a standardized operational definition that combines model quality with both model
  capacity and compute cost".
