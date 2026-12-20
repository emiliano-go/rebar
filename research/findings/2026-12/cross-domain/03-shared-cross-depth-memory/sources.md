# Sources

## 2610.05484 - Universal Test-Time Training
- Authors: Zefan Cai, Qinzhe Hu, Ziqiao Ma, Hao Tan, Junjie Hu.
- Date: arXiv:2610.05484, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.05484
- Exact numbers:
  - Abstract: "uTTT-MoE reaches 15.5 and 27.9 RULER accuracy at 124M and 760M, 2.6
    and 2.1 points above its layer-private counterpart at equal state and active
    compute"; "0.92 dB in view-23 object PSNR in routed models and 0.76 dB in dense".
  - §4.2: "uTTT-MoE also trains up to 1.39x faster than TTT-MoE"; "without [load
    balancing] the busiest expert receives 5.9x its even share of the token heads at
    124M and 9.6x at 760M, against 1.4x and 1.8x for the reported uTTT-MoE"; "At
    124M removing it costs uTTT-MoE 4.6 RULER points and TTT-MoE 2.8".
  - §4.2: "The read-output probe's local Jacobian reaches all 7 earlier deep-layer
    write locations in uTTT-MoE and none in TTT-MoE across 300 Books3 documents";
    "freezing state writes raises loss by 7.98 mnat in Full and 1.13 mnat in Cut".
  - Table 2: at 124M uTTT-MoE PTL 3.0857, RULER 15.46; full-attention Transformer
    3.0869, RULER 16.52; at 760M 2.5768 / 27.85 vs 2.5978 / 34.16.

## 2605.12476 - Routers Learn the Geometry of Their Experts
- Authors: Sagi Ahrac, Noya Hochwald, Mor Geva (Tel Aviv University).
- Date: arXiv:2605.12476, submitted 2026-05.
- URL: https://arxiv.org/abs/2605.12476
- Exact claims: "the router weights for the selected expert and the expert weights
  processing it receive gradients along the same input direction, differing only in
  scalar coefficients"; auxiliary losses make "distinct router directions nearly
  three times more similar to each other"; the online K-Means router "achieves the
  lowest load imbalance with only a modest perplexity increase" on an 11B SMoE
  trained for "approximately 50B tokens".

## 2609.33093 - How Linear Attention Remembers
- Date: arXiv:2609.33093, submitted 2026-09. URL: https://arxiv.org/abs/2609.33093
- Quoted: in hybrids "recurrent/local replacement recovers less than 1%, whereas KV
  replacement recovers over 99%" (§4.1).
