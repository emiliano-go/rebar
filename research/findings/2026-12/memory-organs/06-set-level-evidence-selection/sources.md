# Sources - Set-level selection

## 2611.40954 - VERNIER: Compare Before You Pack (2026-11-30)
- arXiv: https://arxiv.org/abs/2611.40954
- Section 3: 32 candidates compared in one bidirectional forward pass, "no
  positional embeddings", "exchanging dates, updates, and competition
  symmetrically across 33 nodes in under 1 ms".
- Section 3.2: exact knapsack DP (0.22 ms CPU) maximizing sum(p_i - tau) under
  token budget, tau = 0.05.
- Table 1 (LongMemEval-S 3-model avg): 80.7 vs Rerank-TopK 78.1, HippoRAG2 73.0,
  Naive RAG 71.0; tokens 0.6k vs 1.5k.
- Table 1c (UtilMem OOD): 42.2 vs 42.6 for RawReranker.
- Section 3: "raw pointwise probabilities often collapse".

## 2610.09348 - Relevance Is Not Sufficiency (2026-10-07)
- arXiv: https://arxiv.org/abs/2610.09348
- Abstract: "the top-ranked memories can each be relevant while jointly omitting
  a complementary fact that the answer requires, especially for multi-session and
  temporal questions."
- Abstract: "on LONGMEMEVAL-S it raises judged accuracy from 72.4% to 82.2% and
  Turn Hit to 91.4%."
- Abstract: Budgeted Flat Reconstruction builds sufficient sets with Formal
  Concept Analysis for Memory Selection (FCA-MS), then acquires unseen records
  through deeper text search or complementary entity/session views until budget.

## 2611.32088 - From Memory Access to Evidence Sufficiency (BiDE-Mem) (2026-11-24)
- arXiv: https://arxiv.org/abs/2611.32088
- Abstract: "relevance is an item-level property, whereas answering is a
  set-level requirement: the retrieved evidence must jointly establish the
  facts, relations, temporal conditions, and state constraints required by the
  question."
- Abstract: "BiDE-Mem improves accuracy by 6.23 points on LoCoMo and achieves
  91.80% overall accuracy on LongMemEval."

## 2609.19877 - JustMem (2026-09-17)
- arXiv: https://arxiv.org/abs/2609.19877
- Abstract: memory access along "discovery breadth" and "reading fidelity";
  LOOKUP, COMPOSE, REPLAY.

## 2610.30755 - RAW-RAG (2026-10-22)
- arXiv: https://arxiv.org/abs/2610.30755
- Section 5.2 / Table 9: P(path | result) 62.34% (RAW-RAG), 56.70%
  (MemMachine), 24.03% (MemOS), 9.62% (MemU).

## 2612.28614 - Proxiima (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Section 3: LoCoMo retrieval budget k=20 -> k=50 adds +2.1-3.5 points.

## Why these papers

They each formalize the same gap - item relevance vs set sufficiency - and solve
it with a different mechanism (joint scoring + knapsack, concept-lattice
requirements, typed demands, breadth/fidelity control), plus the path-coverage
measurement that shows why value-only sets fail.
