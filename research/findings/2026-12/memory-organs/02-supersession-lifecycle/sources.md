# Sources - Supersession lifecycle

## 2608.07429 - TEPA (2026-08-07)
- arXiv: https://arxiv.org/abs/2608.07429
- Abstract: "TEPA represents observations as keyed precedents and revokes active
  precedents when fresh evidence contradicts them under the same key, allowing
  retrieval to draw from current evidence while preserving revoked history for
  audit."
- Abstract: "append-only and last-write-wins memory fell below no memory during
  full reversal (append-only and last-write-wins both 0.210, no memory 0.309, TEPA
  0.950)".

## 2612.04831 - LongMemOS (2026-12-03)
- arXiv: https://arxiv.org/abs/2612.04831
- Section 2.2: "Explicit supersedes Chains and Async Consolidation: Policy or fact
  revisions are linked via explicit supersedes edges separating Active records
  from Superseded history while preserving Time-Travel auditability."
- Table 2: CR-SH 91.00% (91/100), CR-MH 10.00% (10/100).

## 2609.03201 - MemoryLACE: Memory Lifecycle-Aware Consolidation and Evidence Retrieval (2026-09-02)
- arXiv: https://arxiv.org/abs/2609.03201
- Abstract: "MEM LACE preserves atomic natural-language memories and their
  provenance while connecting related entries through sparse local relations for
  merge, supersession, and contradiction."
- Abstract: "Across BEAM and StructMemEval ... MEM LACE achieves the highest
  overall performance in same-backbone comparisons while reducing end-to-end
  runtime on BEAM by 66.6% relative to Hindsight".
- Table I (BEAM 100K, Qwen3.5-4B): MemoryLACE overall 45.4 vs Hindsight 40.1;
  abstention 88.8 vs 50.0; contradiction 36.6 vs 6.6; knowledge update 25.0 vs
  30.0.
- Table I (9B): MemoryLACE 51.9 vs Hindsight 50.3; Hindsight retains +8.7 points
  temporal reasoning, +5.2 information extraction, +4.9 summarization.
- Table III (StructMemEval, GPT-5.5): MemoryLACE overall 52.08 vs Mem-Agent 35.00;
  state tracking 100.00 vs 57.00; tree-based 100.00 vs 50.00; recsys 8.33 vs
  33.00.
- Table II: total runtime 7 h 31 min vs 22 h 30 min (2.99x).

## 2611.10683 - TransMem: Transition-Aware Retrieval for Evolving Personal Memory (2026-11-07)
- arXiv: https://arxiv.org/abs/2611.10683
- Abstract: "TRANS MEM stores preference updates as explicit retrieval units
  alongside ordinary factual memories ... detects shift events, and grounds them
  as transition records."
- Section 3.2: "the largest improvement reaching 4.84 overall points."
- Table 3 (PersonaBench, lexical F1): TransMem overall 24.67 vs LightMem 22.43
  (Qwen3-8B); 30.38 vs 28.38 (Qwen3.5-27B).
- Section 3.5: ChronoExpand 53.47%/46.51%, FlatTrans 54.32%/46.92%, TransMem
  56.84%/48.03%.

## 2611.20927 - LEDGER: Auditable Agent Memory Under Change (2026-11-16)
- arXiv: https://arxiv.org/abs/2611.20927
- Abstract: "Each fact keeps its source and the period in which it held."
- Abstract: "on the coding workload, LEDGER+EP answers 94.3% of questions
  correctly on five development seeds and 91.1% on five held-out seeds, against
  82.1% and 83.3% for full replay".
- Section V-A: full replay evidence clean in 21.9% of probes; LEDGER 91.7%.
- Section V-A (deletion): full replay sent the deleted value in 46 probes,
  transcript RAG 39, Mem0 18; "LEDGER and LEDGER+EP sent no deleted value, in
  either mode."
- Section V-C: over 540 simulated days full replay falls 89.4% -> 70.5%,
  transcript RAG 88.0% -> 66.5%, forbidden-value share grows 29% -> 55% and
  25% -> 47%; LEDGER stays 85.0-93.3% with 1-3% of probes affected.

## 2607.27834 - MemTxn (2026-07-30)
- arXiv: https://arxiv.org/abs/2607.27834
- Abstract: "MemTxn verifies whether an update is supported only by its source. It
  also selects the visible version when facts conflict and restores the
  application-visible state after a fault."
- Abstract: "On an item-disjoint audit, MemTxn accepts all 60 supported originals
  and rejects all 179 hard negatives."
- Abstract: "On MemoryAgentBench FactConsolidation, MemTxn achieves the highest
  average F1 across all twelve answer-model configurations. It outperforms Dense
  by 17.06-24.07 points in five representative settings."

## 2612.28614 - Proxiima / FAP+G (2026-12-17)
- arXiv: https://arxiv.org/abs/2612.28614
- Table 1, I1: "For a supported revision v' of v ... derived replaces(v', v) holds,
  and v's content payload remains intact. Observations and revisions always
  append; forgetting/restoring, owner transfer, captured schema evolution, and
  hard erasure (retaining an erased-target kind witness) are dedicated lifecycle
  operations."

## 2610.09193 - last-write resolver (2026-10-06)
- arXiv: https://arxiv.org/abs/2610.09193
- Abstract: newest-statement-wins resolver answers 80.25% of MAB CR under the
  official metric.
