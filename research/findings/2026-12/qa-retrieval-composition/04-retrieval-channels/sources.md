# Sources

1. **2610.13277** - Beyond the Final Embedding: Retrieving Memories from Token-Level Evidence. 7 Nov 2026 (v3). https://arxiv.org/abs/2610.13277
   - Abstract: "Query adaptation further increases the gains to 13.3 and 14.3 percentage points in average Recall@10 and NDCG@10 on Qwen3-Embedding-4B."
   - Section 5.1, Table 2: Qwen3-Embedding-4B 62.5 -> 73.8 (training-free) -> 75.7 R@10; 48.0 -> 59.9 -> 62.3 NDCG.
   - Section 5.1: "On Qwen3-Embedding-4B, LoCoMo Recall@10/NDCG@10 rises from 41.6/29.9 to 67.8/53.6, and LongMemEval from 59.2/47.1 to 95.9/88.2."
   - Section 5.2: LoCoMo accuracy 63.44% -> 67.86%; LongMemEval 67.80% -> 72.60%; gains +3.51 to +16.95 (LoCoMo) and +1.20 to +12.60 (LME) across 8 backbones.
   - Table 5: full index 153.93 MiB / 29.21 ms vs Qwen3-0.6B 2.23 MiB / 16.66 ms; SQ4 storage -81.4 to -85.9%.
2. **2608.27925** - Entity-Memory Graph Retrieval Improves Evidence Coverage in Long-Conversation Question Answering. 28 Aug 2026. https://arxiv.org/abs/2608.27925
   - Table 1: recall 79.7468 -> 84.4842; Table 2: semantic channel vs entity-only +17.4634 recall / +5.0780 F1; no sequence expansion +1.6728; no entity fusion +4.7626.
3. **2610.36991** - SpectRAG. 10 Nov 2026. https://arxiv.org/abs/2610.36991
   - Table 6: recall 91.8, R@10 84.0, MRR 70.4; Hybrid MRR 79.1. Table 7: EM 71.2 vs LightRAG 70.5.
4. **2610.23313** - MemCompile. 16 Oct 2026. https://arxiv.org/abs/2610.23313
   - Table 2: Cell-only route 71.88, BM25-only 77.53, full 80.52; Section 4.3: removing Cell-routed candidates reduces final recall to 81.54% (-3.96 pp).
