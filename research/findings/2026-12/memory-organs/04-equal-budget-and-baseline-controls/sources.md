# Sources - Controls

## 2612.28614 - Proxiima / Substrate Before Synthesis (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Section 5.3: "Comparing a 26-slot summary-indexed system against a 20-slot
  baseline creates an illusion that offline summaries improve retrieval. Once
  plain flat search is given the exact same 26-slot limit, that advantage
  disappears completely while offline consolidation adds cost and 2.70x-2.80x
  retrieval latency."
- Section 5.3: fap - raw(k=20): +2.28 pts, p=0.0020 (409/438 vs 399/438);
  fap - raw(k=26): exact tie 409/438, p=1.00.
- Section 5.3: LongMemEval-S multi-session (n=133), Haiku: -7.52 points (79.70%
  vs 87.22%, p=0.0213) despite tied evidence recall.
- Section 3: macro vs micro |difference| 0.12-8.11 points across 30 run-judge
  pairs.

## 2610.09193 - Bookkeeping, Composition, or Unreachable Gold? (2026-10-06)
- arXiv: https://arxiv.org/abs/2610.09193
- Abstract: the newest-wins rule answers 80.25% (74.5% on held-out lists) of MAB
  Conflict Resolution under the official metric.
- Abstract: 67 items with unreachable gold; two long-context models score 84.7%
  and 82.6% on rule-solvable items vs 10.4% and 11.9% on those 67.

## 2610.05343 - MemStrata (2026-10-04)
- arXiv: https://arxiv.org/abs/2610.05343
- Abstract: 475/500 LongMemEval-S and 1,400/1,540 LoCoMo source-aware; 463/500
  and 1,205/1,540 reference-only on the same answers.
- Abstract: "A same-reader full-history control with about 4.7 times the
  evidence scores 464/500 reference-only and 470/500 (94.0%) source-aware;
  neither difference is decisive. Keyword-only selection at the same budget
  scores 425".
- Abstract: "A same-seed replay of unchanged requests changed 1.5-2.3% of
  labels."

## 2610.30755 - RAW-RAG (2026-10-22)
- arXiv: https://arxiv.org/abs/2610.30755
- Abstract: naive dense retrieval + reranking over raw history ranks first in six
  of seven benchmark-model settings.

## 2610.29823 - MemoryTax: The Bitter Lesson of Agent Memory (2026-10-21)
- arXiv: https://arxiv.org/abs/2610.29823
- Abstract: "Agent memory is a costly patch for a weak model: Mem0 beats full
  context only with GPT-4o-mini, and its build alone costs more than a whole
  full-context rollout. Agent memory also has a ceiling, set by the model that
  writes it: a stronger reader does not recover what a weaker writer left out."
- Caveat in abstract: one LoCoMo conversation (419 turns, 152 questions), one run
  per cell.

## 2608.00009 - AgentMemBench (2026-06-16)
- arXiv: https://arxiv.org/abs/2608.00009
- Abstract: external key-value store dominates (macro Recall@5 0.792, MRR
  0.677, Answer F1 0.156, Faithfulness 0.354); on LoCoMo long-range recall,
  in-context windowing, web-augmented, graph episodic and compression strategies
  retrieve Recall@5 <= 0.005 while the key-value store reaches 0.573.

## 2605.07313 - When Stored Evidence Stops Being Usable (2026-05-08)
- arXiv: https://arxiv.org/abs/2605.07313
- Abstract: "On LongMemEval, HippoRAG stays within the two-call budget but loses
  16-20 percentage points in budget-compliant reliability as irrelevant sessions
  are added."

## 2612.25039 - Lossless Is Not a Benchmark Score (2026-12-15)
- arXiv: https://arxiv.org/abs/2612.25039
- Abstract: "a text matcher found none of one PersonaMem-v2 category's 509 dev
  gold turns in the delivered context, and only one is verbatim in the ingested
  32k histories."
- Abstract: leaderboard rows "ran no compaction and no host ingest path" and
  cannot stand in for a storage audit.

## Why these papers

Each contributes one independent control failure: budget (Proxiima), trivial
resolver (2610.09193), lexical control (MemStrata), naive baseline (RAW-RAG),
reader strength (MemoryTax), storage-strategy protocol (AgentMemBench), scale
(2605.07313), and audit (2612.25039).
