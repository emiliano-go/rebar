# Sources

## 2612.20740 - An Empirical Study of Limited Fast-Weight Utilization (In-Place TTT)
- Authors: Jiyeon Kim, Shuaichen Chang, Dongkyu Lee, Aditya Chattopadhyay, Peng Shi,
  Hideo Kobayashi, Yi Xiang, Luca Zancato, Jiarong Jiang (KAIST / AWS AI Lab).
- Date: arXiv:2612.20740, submitted 2026-12.
- URL: https://arxiv.org/abs/2612.20740
- Exact numbers (Table 2, RULER, average of six variants):
  - TTT-Effect (on minus off): "0.0" at 16K, "0.1" at 32K, "0.0" at 64K, "-1.1" at 128K.
  - TTT-Benefit over standard-CPT: -0.3 at 32K, -0.4 at 64K, -1.2 at 128K.
  - Best individual variant at 32K: Frobenius+beta, +0.4 benefit, +0.3 effect.
- Quoted (abstract): "In-Place TTT can alter model performance without inducing a
  corresponding reliance on inference-time fast-weight updates"; "larger fast-weight
  updates can better incorporate information from the current context, but
  increasingly interfere with capabilities already encoded in the pretrained model".

## 2610.05484 - Universal Test-Time Training
- Date: arXiv:2610.05484, submitted 2026-10. URL: https://arxiv.org/abs/2610.05484
- Attribution evidence quoted: "the read-output probe's local Jacobian reaches all 7
  earlier deep-layer write locations in uTTT-MoE and none in TTT-MoE"; "freezing
  state writes raises loss by 7.98 mnat in Full and 1.13 mnat in Cut".

## 2609.33093 - How Linear Attention Remembers
- Date: arXiv:2609.33093, submitted 2026-09. URL: https://arxiv.org/abs/2609.33093
- Quoted: hybrids recover "less than 1%" from recurrent/local replacement versus
  "over 99%" from KV replacement (§4.1); "Memory load has a substantially larger
  effect than elapsed context alone" (§4.2).
