# 06 - Evidence selection is set-level: compare candidates against each other, then pack

- **Date:** 2026-12-19
- **Confidence:** high on the framing, medium on Rebar-specific magnitude
- **Promise for Rebar:** high (a deterministic approximation is implementable without training)

## Claim

Retrieval scores turns in isolation, but answering needs a *set*: the reader
needs the date that disambiguates two visits, the update that makes a value
current, the second hop that connects two facts. A turn can be highly relevant
alone yet redundant or misleading in the set; another can be individually
low-ranked yet necessary to complete it. Systems that (a) compare candidates
jointly, (b) decompose the question into information requirements, and (c) pack
the selected set under an explicit budget outperform pointwise top-k at equal or
smaller token budgets.

## Cross-paper evidence

1. **Set-level bidirectional scoring (2611.40954, VERNIER).** Frozen
   non-LLM front end retrieves 80 turns, trims to 32 candidates; a 1.7B LoRA
   model scores all 32 candidates jointly in one forward pass with no positional
   embeddings ("exchanging dates, updates, and competition symmetrically across
   33 nodes in under 1 ms"), then an exact knapsack DP packs a subset under the
   budget with threshold tau=0.05. Results (3-model average): LongMemEval-S
   **80.7** vs Rerank-TopK **78.1**, HippoRAG2 73.0, Naive RAG 71.0; LoCoMo
   74.5 vs 73.9; LongMemEval-M (1.5M) **78.0** vs **75.0**. Prompt tokens 0.6k
   vs 1.3-1.5k. Caveat: on out-of-distribution UtilMem it does not gain
   (42.2 vs 42.6). "Raw pointwise probabilities often collapse".

2. **Requirement decomposition + acquisition (2610.09348, BFR).** Formal
   Concept Analysis decomposes the question into information requirements and
   selects a compact candidate subset that jointly covers them, then repeatedly
   acquires unseen records through deeper search or complementary entity/session
   views until budget end. On LongMemEval-S judged accuracy rises from
   **72.4% to 82.2%**, Turn Hit **91.4%**. The paper's premise: "the top-ranked
   memories can each be relevant while jointly omitting a complementary fact that
   the answer requires".

3. **Typed demands (2611.32088, BiDE-Mem / MemPath).** "Relevance is an
   item-level property, whereas answering is a set-level requirement: the
   retrieved evidence must jointly establish the facts, relations, temporal
   conditions, and state constraints required by the question." It formalizes a
   demand-evidence support relation and improves accuracy by **6.23 points** on
   LoCoMo and reaches **91.80%** on LongMemEval.

4. **Breadth vs fidelity (2609.19877, JustMem).** Memory access has two
   dimensions: discovery breadth (how widely to search) and reading fidelity
   (read the compact memory or replay the original conversation). LOOKUP handles
   local evidence, COMPOSE broadens discovery for distributed evidence, REPLAY
   recovers exact details that compression may drop.

5. **Values without paths (2610.30755).** Retrieving the answer values is not
   the same as preserving the relations that make them usable: path coverage
   conditional on result coverage ranges from **9.62%** (MemU) to **62.34%**
   (RAW-RAG). A set that contains the values but not the dependency path fails
   multi-hop questions.

6. **More budget is a weak lever (2612.28614).** k=20 -> k=50 adds only
   **2.1-3.5 points**; the order and composition of the set matter more than its
   size.

## Recurring mechanism

1. **Candidate pool** from cheap recall (hybrid lexical + dense + temporal).
2. **Requirement decomposition:** what the question needs (entity, attribute,
   time, update state, relation, aggregation).
3. **Joint scoring / set comparison:** candidates scored against each other and
   against the requirements, not against the query alone.
4. **Redundancy pruning:** drop near-duplicates and outdated versions.
5. **Budgeted packing:** knapsack/DP under token budget with a utility threshold.
6. **Role labels:** current / historical / supporting / conflicting, so the
   reader sees the structure.

## Contradictions and failure modes

- Set-level learned selectors do not automatically generalize OOD (VERNIER's
  UtilMem result), and training a selector needs synthetic data (537 dialogues)
  which may encode domain patterns.
- Requirement decomposition can miss a requirement that is implicit (the BFR
  approach needs "unseen records" acquisition to compensate).
- Packing optimizes a surrogate (additive utility); dependencies between turns
  break additivity (VERNIER acknowledges the additive surrogate).
- Over-pruning removes context needed for disambiguation: Proxiima's multi-session
  drop (-7.52) is a warning.

## Applicability to Rebar

Rebar can implement a deterministic version now, without training:

1. **`requirements` organ:** parse the query into typed needs using rules -
   entities mentioned, date/time expressions, superlatives ("latest", "first"),
   update cues ("still", "now", "changed"), comparison cues, and list/aggregation
   cues. Output a checklist.
2. **`set_selector` organ:** greedy weighted set cover over the checklist, where
   each candidate covers some needs; add a redundancy penalty for near-duplicate
   turns and a penalty for superseded versions (finding 01/02); then exact
   knapsack packing by token length with utility = covered needs - redundancy.
3. **`role_labeler`:** label each packed item current/historical/supporting/
   conflicting.
4. **Fusion:** the core fusion receives the packed unit plus its uncovered
   requirements; a rule can request one extra retrieval round for uncovered needs
   (bounded, like JustMem's COMPOSE/REPLAY).

This is the same shape as VERNIER/BFR but with rules instead of a trained head;
it is testable in isolation with the coverage metrics from finding 10.

## Expected gain and risk

- **Expected gain:** fewer prompt tokens for equal or better accuracy
  (VERNIER: 0.6k vs 1.3-1.5k, +2.6 points on LME-S average); for Rebar, where
  context is byte-level and precious, the token reduction may matter more than
  the accuracy. Multi-session and temporal questions should benefit most.
- **Risk:** rule-based requirement parsing misses implicit needs; set cover can
  pick redundant-but-diverse items; packing may drop the turn that carries the
  exact number. Mitigate with a fallback margin (always include top-1 per
  uncovered need) and with per-type evaluation.
- **Interaction with core fusion:** selection must not bypass mandatory fusion;
  pass the packed set as one channel with its own provenance.
