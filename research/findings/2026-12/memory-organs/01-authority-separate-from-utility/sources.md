# Sources - Authority vs utility

## 2609.37474 - Authority Before Utility: Non-Compensatory Control for Persistent LLM Memory (2026-09-26)

- arXiv: https://arxiv.org/abs/2609.37474
- Abstract: "A fixed finite penalty applied to an unnormalized utility score cannot
  guarantee exclusion under arbitrary positive-affine reparameterization of that
  score; by contrast, rank-normalized compensation is scale-invariant and therefore
  forms a stronger empirical comparator."
- Abstract: "Across 185 HELDOUT units in 28 dependency clusters, HARD exclusion
  yields 4.04% balanced construct error versus 19.66% for locked SOFT, a paired
  difference of 15.61 points with a 20,000-replicate cluster-bootstrap 95% interval
  of [13.07,18.76]."
- Section 5 / Table 1: HARD current recall 91.92%, SOFT 89.52%; HARD forgetting
  absence 100.00%, SOFT 71.17%.
- Section 5: "The decomposition is important. Current recall differs by 2.40
  points, whereas forgetting absence differs by 28.83 points."
- Section 5: "At the unit level HARD is better on 95 units and tied on 90; SOFT is
  better on none under this scorer."
- Section 4.4: the endpoint is "construct-coupled" and HARD can change prompt
  occupancy; the authors classify the result as operator-comparison evidence.

## 2608.07429 - TEPA: Revoking Stale Memories for Conflict-Robust Language Agents (2026-08-07)

- arXiv: https://arxiv.org/abs/2608.07429
- Abstract: "In controlled drift over 50 seeds, append-only and last-write-wins
  memory fell below no memory during full reversal (append-only and last-write-wins
  both 0.210, no memory 0.309, TEPA 0.950), and the same pattern reproduced under
  real file execution (append-only 0.203, no memory 0.298, TEPA 0.950)."
- Abstract: "On clean MemoryAgentBench SH-6k, TEPA matches a strong last-write-wins
  cache, confirming that current-key replacement is the decisive operation for
  single-hop fact consolidation."
- Abstract: "Boundary tests on multi-hop and very long-context MemoryAgentBench
  settings expose retrieval-chain and context-selection bottlenecks beyond
  fact-level validity tracking."

## 2610.36308 - When Retrieval Is Not Enough: Obsolete Facts in Agent Memory (2026-10-26)

- arXiv: https://arxiv.org/abs/2610.36308
- Abstract: "replacing one unrelated statement with the obsolete competing
  statement reduces accuracy from 100% to 44.6% for Qwen2.5 and from 100% to 87.8%
  for Qwen3-14B, with all 50 harmful paired flips classified as stale."
- Abstract: "These results suggest that retrieving the correct fact is not enough.
  An obsolete competing statement can be more harmful than an unrelated piece of
  evidence of the same size."
- Section 3.1: BM25 accuracy on 6K history falls from 45% at 64 evidence tokens to
  32% at 512; 14 questions are correct only at 64, one only at 512 (p = 9.77e-4).

## 2610.09193 - Bookkeeping, Composition, or Unreachable Gold? (2026-10-06)

- arXiv: https://arxiv.org/abs/2610.09193
- Abstract: "Under the official metric the rule answers 80.25% of the questions
  (74.5% on the three held-out lists)."
- Abstract: "67 items have a released gold that the last-write graph cannot reach
  but overwritten statements would ... such items are a third of the multi-hop
  questions at 262K."
- Abstract: "Two long-context models and our pre-registered approximate
  re-implementation of the benchmark's BM25 agent ... score 84.7%, 82.6% and 41.6%
  on the items the rule solves against 10.4%, 11.9% and 6.0% on those 67."

## 2612.04831 - LongMemOS (2026-12-03)

- arXiv: https://arxiv.org/abs/2612.04831
- Section 1: explicit supersedes version chains separate "Active records from
  Superseded history while preserving Time-Travel auditability."
- Table 2: MemoryAgentBench CR-SH 91.00% (91/100), CR-MH 10.00% (10/100).
- Section 6: "MAB CR-MH Multi-Hop Conflict Resolution (10.00%, 90/100 failed):
  Among the 90 failed items, 30 dossiers contained a qualifying literal
  reference-answer match (>= 4 characters) and 60 dossiers did not."

## 2612.28614 - Substrate Before Synthesis / Proxiima (2026-12-17)

- arXiv: https://arxiv.org/abs/2612.28614
- Abstract: "On BEMULA lite, Proxiima retracted all 165 listed descendants of the
  targeted Facts. Among 69 eligible responses, the Haiku judge flagged 28
  disclosures of forgotten information and the Sonnet judge flagged 23."
- Section 2 / Table 1, invariant I1: forgetting/restoring and hard erasure are
  "dedicated lifecycle operations" over an append-only revision log.

## Why these papers

They cover the same mechanism from four angles: a formal scale-invariance argument
(2609.37474), a reversal stress test where stale memory scores below no memory
(2608.07429), a controlled single-statement substitution (2610.36308), and the
benchmark-level bookkeeping audit (2610.09193), plus the two system reports that
show where the mechanism currently fails at scale (2612.04831, 2612.28614).
