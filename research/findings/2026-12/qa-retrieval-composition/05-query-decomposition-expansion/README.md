# Query decomposition and expansion: select evidence first, expand once

## Claim

LLM query expansion helps mainly by exposing evidence that the original query's
vocabulary could not reach. The best-performing recipe is not iterative
rewriting: decompose the question into observable requirements/subquestions,
retrieve for each, pool and select a compact evidence set, then do one grounded
expansion round. Iterating further adds little and can add noise. Training the
decomposition sub-skill with retrieval rewards is cheaper and generalizes
better than training the end task with judge feedback.

## Mechanism

- Multi-hop and temporal questions contain implicit entities that are absent
  from the question text (EviCover: 63.3% of support turns have zero content-word
  overlap with their question; PRAGMA: dense retrieval gets 62.48 Recall but
  0.00 Exact Recall on Trajectory-Align).
- Different reformulators retrieve different relevant documents even when they
  agree on which queries are answerable, so pooling them increases coverage.
- Once a pool exists, the informative step is *selection* of conditioning
  documents, not generating more expansions.
- A decomposition stage also produces provenance: each subquestion can be
  checked against the evidence that was retrieved for it.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2609.14875 EviQE | Reformulators: query hit rates 0.964/0.951/0.991/0.944, per-source document coverage only 0.072/0.092/0.015/0.101; pooling improves over strongest single source by +0.043 to +0.153. EviQE LLM-Score: DL avg .5760 vs ThinkQE .5494 (+4.8%), BEIR .5513 vs .5343 (+3.2%). Best QR control .5530/.5166; Best Single oracle .5571/.5419. |
| 2609.14875 | Iteration: BEIR average .5513 (round 1) -> .5436 -> .5413; "a single expansion round conditioned on carefully selected documents outperforms multiple rounds of iterative expansion operating over weaker document sets". |
| 2611.10170 EviCover | Requirement-guided discovery accumulates 217/327 support turns vs 172 flat (+0.049 ER, CI [.028, .067]); top-60 .575. But final complete proof sets only 36 -> 38. |
| 2609.07093 MemLoc | QA judge with extract+rerank+cue: LME-S 65.60 -> 67.20; locator training N@5 84.18 (untrained) -> 84.77 SFT -> 86.42 GRPO -> 88.08 SHPO -> 88.62 SFT+SHPO. |
| 2611.15538 QDRAG | Fine-tuning on query decomposition generalizes better than fine-tuning the downstream attributable-RAG task; feedback cost 2h (retrieval reward) vs 28h (LLM-judge feedback). |

## Recurring pattern and effect sizes

- Expansion raises discovery recall by ~3-5 points and complete-set recall by
  small amounts unless selection is also improved.
- One round is enough; 2-3 rounds cost 0.7-1.0 points on BEIR.
- Sub-skill supervision is 14x cheaper and transfers better.

## Contradictions and limits

- EviQE's gains are IR metrics (nDCG@10), not memory-QA answers.
- EviCover shows decomposition alone does not fix final answer quality; the
  bottleneck moves to selection.
- Decomposition can drift: generated requirements may be wrong or unanswerable,
  and the provenance audit is what keeps it honest.

## Transfer to Rebar

**Organ:** a `decompose` head that emits 1-4 observable requirements, retrieves
per requirement, audits that each requirement's evidence cites real source IDs,
and passes the union to the set selector (finding 02). Train it on synthetic
multi-hop dialogues with retrieval-reward supervision, not on end-task judge
labels.

**Expected LME effect:** +2-4 pp on multi-hop/temporal if discovery is binding;
small if the pool already contains gold. On BFCL, per-argument subquestions can
surface schema constraints for argument generation, but the main effect is
expected on tool selection.

**Risks:** requirement hallucination, provenance-audit cost (17 extra LLM calls
per question in EviCover), and over-expansion.
