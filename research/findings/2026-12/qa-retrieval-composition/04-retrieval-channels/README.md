# Cheap extra retrieval channels over representations you already have

## Claim

The most transferable retrieval gains come from adding structure to matching,
not from rebuilding memory: token-level late interaction over the encoder's
existing states, entity links over verbatim turns, and graph/spectral expansion
over chunks. Each raises evidence recall substantially at modest cost; none, by
itself, reliably raises final answer quality.

## Mechanism

- **Token-level sparse matching (2610.13277):** memory token states are encoded once and indexed with source IDs; each query token retrieves global top-k matches; per-memory score averages the max matched similarity with a clipped fallback floor; fused with pooled similarity after per-query z-normalization.
- **Entity-memory graph (2608.27925):** verbatim turns are nodes, normalized entities are shared nodes, chronological edges connect neighbours; query path is entity gating -> fusion -> one-hop chronological recovery -> dense backfill.
- **Cell/graph routing (2610.23313, 2610.36991):** compact derived descriptors route to source packets, or graph expansion plus spectral diffusion re-ranks chunks before token-budgeted selection.

All three reuse a frozen encoder and add an index or a routing layer rather than
a new generative model, so they are CPU-deployable and composable with RRF.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2610.13277 token-level | Qwen3-Embedding-4B, 8 tasks: R@10 62.5 -> 73.8 training-free, 75.7 with query adapter; NDCG@10 48.0 -> 59.9 -> 62.3. LongMemEval R@10 59.2 -> 95.9; LoCoMo 41.6 -> 67.8. Downstream LME accuracy 67.80 -> 72.60, LoCoMo 63.44 -> 67.86. |
| 2610.13277 cost | Full token index 153.93 MiB vs 2.23 MiB single-vector on LoCoMo; 29.21 ms vs 16.66 ms query. SQ4 cuts storage 81.4-85.9% with +0.33/+0.19 mean metric change. |
| 2608.27925 entity graph | Evidence recall +4.7374 at top-25 (p=0.0002); at every cutoff 5-50; F1 null everywhere. Component: semantic channel vs entity-only +17.4634 recall and +5.0780 F1; entity-score fusion +4.7626 recall; sequence expansion +1.6728. |
| 2610.36991 SpectRAG | MultiHopRAG overall recall 91.8 vs LightRAG 65.6 and Hybrid 76.1; MRR 70.4 vs Hybrid 79.1; EM 71.2 vs 70.5. |
| 2610.23313 MemCompile | Cell routing ablation: BM25-only 77.53 judge, Cell-only 71.88, full 80.52; removing Cell candidates costs 3.96 recall. |

## Recurring pattern and effect sizes

- Recall gains: +5 to +37 points depending on channel and benchmark; the
  token-level channel is the largest and simplest (+36.7 R@10 on LME).
- Answer gains: 0 to +4.8 points; only the token-level paper reports a
  downstream gain across many backbones (+1.2 to +12.6 on LME, 7/8 backbones).
- Cost is dominated by index size, not compute: 70x storage for token states,
  ~12 ms extra query latency; entity graph ~52 MB for 2k questions.

## Contradictions and limits

- Entity/spectral graphs raise recall but not F1 (2608.27925) and can lower
  early-rank precision (SpectRAG MRR below Hybrid).
- Token-level matching's downstream gain may partly come from better ordering,
  not just recall; the paper's ablation attributes most to sparse matching
  (vs MaxSim) and fusion, not to the query adapter (+0.3-2.0).
- All channels are evaluated with different readers and prompt protocols, so
  cross-paper answer numbers are not directly comparable.

## Transfer to Rebar

**Organ:** add a token-state late-interaction channel to `organ-rs` retrieval,
storing final-layer token states with source IDs (SQ4-quantized), scoring with HNSW
token search + fallback floor, and fusing with the existing RRF. A second,
cheaper channel is the entity link graph over verbatim turns.

**Expected LME effect:** retrieval recall is the single largest lever observed
(+36.7 R@10 on LME in 2610.13277); if Rebar's coverage is binding (finding 01),
expect several points on temporal and MS. BFCL tool selection may benefit from
token-level schema matching; argument accuracy is less affected.

**Risks:** 70x index growth, token-state compatibility with Rebar's encoder,
fusion-weight drift, and the usual recall-to-answer non-conversion.
