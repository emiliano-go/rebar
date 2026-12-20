# Sources

Convention: arXiv IDs encode the submission month (YYMM); exact days are only
quoted where the paper itself states them. All URLs are `https://arxiv.org/abs/<id>`.

## 2609.33093 - How Linear Attention Remembers
- Authors: Kichang Lee, JaeYeon Park, Songkuk Kim, JeongGil Ko (KAIST / Yonsei / Dankook).
- Date: arXiv:2609.33093, submitted 2026-09.
- URL: https://arxiv.org/abs/2609.33093
- Exact numbers quoted:
  - §4.1: "In pure GDN-340M, recurrent-state replacement recovers essentially the
    full donor effect. In the near-matched hybrid, recurrent/local replacement
    recovers less than 1%, whereas KV replacement recovers over 99%".
  - §4.1: "0.2-3.6% recovered by recurrent interventions versus 96-100% by KV
    interventions" across the Qwen3.5-4B conditions.
  - §4.2: "increasing the number of active associations from K=1 to K=16 reduces
    recall by roughly 30-40 percentage points in GLA-340M and GDN-340M"; "extending
    the fact-to-query distance from 128 to 1024 tokens at fixed K=4 causes only a
    modest decline".
  - §4.2: "Alignment lowers the target margin by about 0.27-0.44 logits".
  - §3.1: blocking the selected write "reduces recall by 36-79 percentage points";
    donor updates make "the donor value ... the later answer in 68-90% of cases".
  - §3.3: "donor answers are transferred in 61-89% of cases, while previously
    correct non-target answers are broken in only 0.4-1.4%".
  - §4.2: "GDN models remain below a 2% non-target break rate through K=32,
    whereas GLA-340M exceeds the 5% criterion from low load onward".

## 2610.21165 - A Survey of Memory-Centric Compression for Large Language Models
- Author: Chaogui Gou (USTB).
- Date: arXiv:2610.21165, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.21165
- Quoted: "we distinguish compute-active memory ... from compute-inactive memory";
  "formulate writing, offloading, recall, retrieval-and-injection, materialization,
  eviction, consolidation, and forgetting as state transitions"; "no benchmark
  jointly covers KV-level compression, memory updating, and systematic cost
  reporting" (Table 4 caption); "HELMET ... shows that synthetic tasks correlate
  weakly with downstream performance".

## 2609.30854 - The KV Cache Is the New Memory Wall
- Authors: not captured in the extracted text (SoK paper).
- Date: arXiv:2609.30854, submitted 2026-09.
- URL: https://arxiv.org/abs/2609.30854
- Quoted: "For Llama-3-70B in BF16, the 140 GB weight footprint alone exceeds the
  80 GB HBM of a single accelerator, and the KV cache of one 128k-token sequence
  adds 42 GB on top"; "below a hardware-specific crossover context length, weight
  traffic dominates and KV compression yields negligible end-to-end speedup";
  "Paging and prefix sharing are lossless"; "Almost every published number is
  correct in isolation. Almost none are jointly interpretable."

## 2610.05484 - Universal Test-Time Training
- Authors: Zefan Cai, Qinzhe Hu, Ziqiao Ma, Hao Tan, Junjie Hu (UW-Madison / Michigan / Adobe).
- Date: arXiv:2610.05484, submitted 2026-10.
- URL: https://arxiv.org/abs/2610.05484
- Quoted: "uTTT-MoE reaches 15.5 and 27.9 RULER accuracy at 124M and 760M, 2.6 and
  2.1 points above its layer-private counterpart"; "uTTT-MoE also trains up to
  1.39x faster than TTT-MoE"; "without [load balancing] the busiest expert receives
  5.9x its even share ... 9.6x at 760M, against 1.4x and 1.8x for the reported
  uTTT-MoE"; "At 124M removing it costs uTTT-MoE 4.6 RULER points".
