# Sources - Multi-hop composition

## 2612.04831 - LongMemOS (2026-12-03)
- arXiv: https://arxiv.org/abs/2612.04831
- Table 2: CR-SH 91.00% (91/100), CR-MH 10.00% (10/100).
- Section 6: "Among the 90 failed items, 30 dossiers contained a qualifying
  literal reference-answer match (>= 4 characters) and 60 dossiers did not.
  Hop-level availability ... remain unmeasured."

## 2610.09193 - Bookkeeping, Composition, or Unreachable Gold? (2026-10-06)
- arXiv: https://arxiv.org/abs/2610.09193
- Abstract: 67 items where "a released gold that the last-write graph cannot
  reach but overwritten statements would ... such items are a third of the
  multi-hop questions at 262K."
- Abstract: long-context models score 84.7% / 82.6% on rule-solvable items vs
  10.4% / 11.9% on the 67; BM25 agent 41.6% vs 6.0%.

## 2610.30755 - RAW-RAG (2026-10-22)
- arXiv: https://arxiv.org/abs/2610.30755
- Section 5.2 / Table 9: P(path | result) 62.34% RAW-RAG, 56.70% MemMachine,
  24.03% MemOS, 9.62% MemU.
- Section 5.2: "Systems that retrieve answer values can still differ
  substantially in preserving their supporting relations."

## 2611.32088 - From Memory Access to Evidence Sufficiency (2026-11-24)
- arXiv: https://arxiv.org/abs/2611.32088
- Abstract: "failures can arise from insufficient access, incomplete demand
  coverage, or ineffective evidence utilization."
- Abstract: BiDE-Mem +6.23 points on LoCoMo, 91.80% on LongMemEval.

## 2611.10683 - TransMem (2026-11-07)
- arXiv: https://arxiv.org/abs/2611.10683
- Track Evolution accuracy: 23.60% -> 21.05% (32k) and 12.26% -> 10.18% (128k)
  for the two backbones (per-category table in the appendix).

## 2608.07429 - TEPA (2026-08-07)
- arXiv: https://arxiv.org/abs/2608.07429
- Abstract: "Boundary tests on multi-hop and very long-context MemoryAgentBench
  settings expose retrieval-chain and context-selection bottlenecks beyond
  fact-level validity tracking."

## 2609.03201 - MemoryLACE (2026-09-02)
- arXiv: https://arxiv.org/abs/2609.03201
- Table I: multi-hop 55.3 (MemoryLACE 9B) vs 50.3 (Hindsight 9B).

## 2609.38353 - TAGGRAPH (2026-09-29)
- arXiv: https://arxiv.org/abs/2609.38353
- Abstract: "On LongMemEval-S, AdaptiveGraph is the strongest graph configuration
  at 0.844 MRR, but BM25 reaches 0.867 and OpenClaw 0.880."

## Why these papers

They isolate the same failure at different layers: benchmark-level CR-MH, the
unreachable-gold audit, path vs value coverage, demand decomposition,
state-tracking degradation with history, validity vs chain tracking, and one
relation-based positive result, plus a caution that graph structure is not
automatically better than lexical retrieval.
