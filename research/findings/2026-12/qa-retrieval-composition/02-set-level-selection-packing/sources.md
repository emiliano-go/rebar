# Sources

1. **2611.40954** - Compare Before You Pack: Single-Pass Joint Evidence Selection for Long-Term Conversational Memory. 30 Nov 2026. https://arxiv.org/abs/2611.40954
   - Section 3.1: 1.7B backbone + rank-32 LoRA, single prefill over [q, c1..c32, <S>], pool-statistics fusion, two-layer bidirectional Transformer without positional embeddings, admission head with learned temperature + sufficiency head.
   - Section 3.2: expected net utility E[u_i] = (R+D)(p_i - tau), exact knapsack DP in 0.22 ms CPU, k_min=2 fallback, tau=0.05 fixed on synthetic validation.
   - Section 5.1: "Removing the bidirectional head (CausalMLP-1.7B) cuts pooled LME-S accuracy by 2.10 pp at fixed tau=0.05 ... lifting normal-order All-Gold EM from 86.6% to 92.6% on LME-S and from 79.8% to 86.0% on LME-M"; "roughly twelvefold smaller reversal-induced shifts"; "removing the cutoff at tau=0 doubles context and cuts LongMemEval accuracy by 2.0-2.5 pp".
   - Section 5.2: exact DP beats score-greedy by "+3.08 pp All-Gold EM".
2. **2611.10170** - Where Did the Evidence Go? 6 Nov 2026. https://arxiv.org/abs/2611.10170
   - Table 4 and Section 6.1: setwise final top-10 .379 vs pointwise .355; "22 complete among ranked candidates but incomplete after top-10 selection".
3. **2610.23313** - From Memory Hits to Answerable Evidence: Query-Conditioned Memory Compilation. 16 Oct 2026. https://arxiv.org/abs/2610.23313
   - Table 3: source-normalized 51.91 -> complementary scheduler 80.84, distinct sources 9.988 and DBR 0 fixed.
4. **2411.06254** - EviRerank: Adaptive Evidence Construction for Long-Document LLM Reranking. 14 Oct 2026. https://arxiv.org/abs/2411.06254
   - Table 6: DL'19 no-AEB/no-SA .728, AEB .735, SA .739, AEB+SA .743; DL'23 .465/.470/.471/.475.
5. **2610.36991** - SpectRAG. 10 Nov 2026. https://arxiv.org/abs/2610.36991
   - Section 3.8: token-budgeted and cluster-aware context selection.
6. **2608.30508** - UtilMem: Benchmarking Evidence Utilization in Long-Term Conversational Memory. 31 Aug 2026. https://arxiv.org/abs/2608.30508
   - Section 5.3: strong-noise NR at k=40 is 47.4 / 56.0 / 57.2 for Qwen3-30B / 235B / Max at recall 1.0.
