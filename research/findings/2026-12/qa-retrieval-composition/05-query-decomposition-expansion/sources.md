# Sources

1. **2609.14875** - EviQE: Evidence Selection for LLM-Based Query Expansion (CIKM 2026). 14 Sep 2026. https://arxiv.org/abs/2609.14875
   - Section 4, RQ1: "query hit rates are consistently high (0.964 on TREC DL 2019, 0.951 on DL 2020, 0.991 on TREC-COVID, 0.944 on TREC-News), yet per-source document coverage is far lower (0.072, 0.092, 0.015, 0.101)".
   - Section 4, RQ2: EviQE DL average .5760 vs ThinkQE .5494; BEIR .5513 vs .5343; Best QR .5530/.5166; Best Single .5571/.5419; agreement-based .5330 and rank-based .5328 on BEIR.
   - Section 4, RQ3: ".5513 ... before declining to 0.5436 and 0.5413 in the second and third rounds".
2. **2611.10170** - Where Did the Evidence Go? 6 Nov 2026. https://arxiv.org/abs/2611.10170
   - Section 6.1, Table 4: requirement-guided accumulated 217 (.664) vs flat top-60 172 (.526); complete sets 63/108 accumulated, 55/108 top-60, 38/108 final.
   - Section 6.1: "63.3% have zero content-word overlap with their question".
3. **2609.07093** - MemLoc: Where to Look and What to Use. 14 Sep 2026. https://arxiv.org/abs/2609.07093
   - Table 3: evidence-only 56.60 -> +MMR 65.60 -> +Extract 66.00 -> +Extract+Rerank 66.60 -> +Cue 67.20 (LME-S).
   - Table 4: locator N@5 84.02 no locator, 84.91 base, 85.57 SFT, 86.68 GRPO, 89.03 SHPO, 88.62 SFT+SHPO.
4. **2611.15538** - Faithful in Steps: Improving Generalization and Citation in RAG via Query Decomposition. 11 Nov 2026. https://arxiv.org/abs/2611.15538
   - Abstract and Section 5.2: "finetuning on the QD task shows better generalizability compared to directly finetuning on the downstream RAGQ task"; Table 5: QD-R 2h vs RAGQ 28h.
