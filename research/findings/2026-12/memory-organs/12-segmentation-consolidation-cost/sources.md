# Sources - Segmentation, consolidation, cost

## 2609.08273 - MemForest (2026-09-08)
- arXiv: https://arxiv.org/abs/2609.08273
- Abstract: event-centric independent units from global semantic similarity +
  local temporal continuity; maximum spanning tree EventTree; progressive
  merging; anchor-guided propagation retrieval.
- Abstract: "preserves 97.1% of the original performance while compressing 50%
  of historical memory, achieving a 1.89x retrieval speedup" (Mem0, LoCoMo /
  LongMemEval / PersonaMem); multimodal "retains 99.7% ... 2.24x".

## 2608.12990 - LycheeMemory V2 (2026-08-13)
- arXiv: https://arxiv.org/abs/2608.12990
- Abstract: semantic segment-level consolidation; "reaching 89.22% on LoCoMo and
  92.20% on LongMemEval-S"; "reduces construction tokens by 86.0% on LoCoMo and
  75.9% on LongMemEval-S without increasing query-time token usage."

## 2611.26427 - MemFolder (2026-11-19)
- arXiv: https://arxiv.org/abs/2611.26427
- Abstract: RecordFolder grounds entity mentions, selects representative yet
  complementary anchors, and consolidates compatible records; ContextFolder
  revises encodings when key facts cannot be recovered.
- Abstract: "on Mem0, RecordFolder retains 99.0% of the original average
  performance across the three text-based benchmarks with 50% fewer records,
  exceeding the strongest baseline by 1.9 percentage points in performance
  retention."

## 2612.05645 - E2Mem (2026-12-03)
- arXiv: https://arxiv.org/abs/2612.05645
- Abstract: redefines the memory unit from isolated chunks to segments
  partitioned by semantic boundaries; reasoning-driven construction; RL
  refinement.

## 2609.33268 - LSTMem (2026-09-27)
- arXiv: https://arxiv.org/abs/2609.33268
- Abstract: per-layer matrix cell state (accumulates) and hidden state (exposes
  via readouts correcting attention); input/forget/output gates; forward
  hidden-state propagation and block-end feedback; higher-layer reconstruction
  gradients refine shallower cell states.
- Abstract: "removing cross-layer hidden-memory propagation degrades
  performance."

## 2612.28614 - Proxiima (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Section 5.3: index-only summaries at equal 26 slots tie flat retrieval
  (409/438, p=1.00), with 2.70-2.80x latency and $16.43 cost.

## 2610.30755 - RAW-RAG (2026-10-22)
- arXiv: https://arxiv.org/abs/2610.30755
- Figure 1: BEAM-1M ingestion 0.3 h vs MemOS 27.0 h.

## 2609.03201 - MemoryLACE (2026-09-02)
- arXiv: https://arxiv.org/abs/2609.03201
- Table II: total runtime 7 h 31 min vs Hindsight 22 h 30 min.

## 2610.29823 - MemoryTax (2026-10-21)
- arXiv: https://arxiv.org/abs/2610.29823
- Abstract: Mem0 "build alone costs more than a whole full-context rollout."

## 2609.36059 - Mnemon (2026-09-28)
- arXiv: https://arxiv.org/abs/2609.36059
- Abstract: from BEAM-100K to BEAM-10M, cost per question grows by a factor of
  1.11.

## Why these papers

They give the positive compression results at a common 50% ratio with retention
(MemForest, LycheeMemory, MemFolder), the segmentation principle (E2Mem), the
architecture-level storage/expression separation (LSTMem), the equal-budget
counterexample (Proxiima), and the cost measurements that make write-time
consolidation a decision rather than a default.
