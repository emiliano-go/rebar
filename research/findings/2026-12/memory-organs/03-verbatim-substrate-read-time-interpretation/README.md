# 03 - Keep the verbatim substrate; put structure beside it, not in place of it

- **Date:** 2026-12-19
- **Confidence:** high that verbatim must be retained; medium on how much structure to add
- **Promise for Rebar:** high (it is an architectural constraint, not a model change)

## Claim

Write-time interpretation is lossy in a way that cannot be repaired later: an
extractor that decides at write time what is a "fact", an "entity" or a
"preference" discards information about questions that have not been asked yet.
The information-theoretic statement is the data processing inequality: for any
fixed write-time transform phi, `I(Y; M, phi(H)) <= I(Y; M, H)`, with equality only
if phi retains everything H says about every future answer. Structure can still
help, but it should be an *index beside the records* (`I(Y; M, H, X) = I(Y; M, H)`)
rather than a replacement for them. Empirically, systems built on this principle
match or beat elaborate write-time builders, and the ones that do beat them add
query-time structure over the raw record.

## Cross-paper evidence

1. **Information argument (2609.36059, Mnemon).** The Markov-chain argument above
   is stated explicitly (Equation 1). It "does not make raw records sufficient:
   the View must still fit B", so read-time selection is the work. Mnemon keeps
   raw dated records, an LLM plans searches (System 2), a decision model judges
   (System 1), and rules/budgets pack a View. Results: LoCoMo **91.7%** and
   LongMemEval-S **83.8%** with gpt-4.1-mini from **<4k tokens** per question
   (92.2% / 94.4% with a reasoning model); cost per question grows **1.11x** from
   BEAM-100K to BEAM-10M (80x more records).

2. **Zero-LLM write (2612.04831, LongMemOS).** A Rust memory OS built around a
   "zero-LLM, zero-learned-embedding write path": incoming turns are stored
   verbatim in an append-only ledger with monotonic sequence numbers and SHA-256
   verification, while graph/lexical indexes are built deterministically beside
   them. LongMemEval-S 95.40%, -M 92.40% with no write-time model.

3. **No semantic structure at all (2608.12888, ReFind).** Unmodified archive,
   lexical turn index, agent-controlled iterative search with chat-native controls.
   MemoryAgentBench mean **58.2**, above the strongest graph/tree systems
   (HippoRAG 2, 53.2) under a matched GPT-4o-mini backbone; LongMemEval-S/M
   **93.2 / 89.3** with GPT-5-mini.

4. **Naive raw RAG is competitive (2610.30755, RAW-RAG).** Dense retrieval plus
   reranking over raw history ranks first in **6 of 7** benchmark-model settings,
   +0.13 to +5.53 points over the strongest agentic memory. It also shows why:
   "Even complete access to transformed memory stores leaves an accuracy gap
   relative to raw evidence" (complete store + gold location still scores 4.06
   points below raw evidence, 57.54 vs 61.60). Ingestion on BEAM-1M: 0.3 h vs
   27.0 h for MemOS.

5. **Substrate before synthesis (2612.28614, Proxiima).** A typed store that
   "preserves observations verbatim and links each conclusion to its evidence".
   Its equal-budget control is the warning: index-only session summaries at 26
   slots did not beat flat retrieval at 26 slots (see finding 04), i.e. the
   summary layer added nothing once budget was controlled.

6. **Zero-build selectors (2611.40954, VERNIER).** Offline indexing uses zero LLMs
   (frozen BGE-M3 + TF-IDF) and a 1.7B set selector; it beats build-time systems
   on LongMemEval-S (3-model average 80.7 vs HippoRAG2 73.0, LightMem 66.7, A-MEM
   54.1, Mem0 48.1) with 0.6k prompt tokens instead of 0.7k-1.7k, at 0 offline
   build tokens vs 30-50M for build-time systems.

7. **Cheap construction, faithful retention (2609.05553, EdgeMem).** "Preserve
   original interaction turns and organize them through complementary content,
   temporal, and episodic cues" via a multi-anchor hypergraph; retrieval returns
   source evidence and reserves LLM use for final answering. LoCoMo: highest
   strict-judge score among seven reproduced systems under a shared prompt, with
   11.77M construction tokens vs 100M for a generative-memory baseline.

## Recurring mechanism

- Append-only, immutable record store (verbatim, timestamped, provenance-tagged).
- Deterministic or cheap indexes (lexical, temporal, entity, graph) that *point
  into* records.
- Query-time interpretation: the question, the recent dialogue and the candidate
  records are known together only at read time, so selection, comparison and
  packing happen then.
- Background consolidation, if any, writes an index or a derived view that is
  validated against the records; it never replaces them.

## Contradictions and failure modes

- This is not "raw always wins". VERNIER's own table shows HippoRAG2 (73.0)
  beating naive RAG (71.0) on LongMemEval-S. MemoryLACE, which adds relations at
  query time, beats Hindsight on BEAM (finding 02). The synthesis is: structure
  helps when it is *query-time* and *beside* the evidence; it hurts when it
  irreversibly replaces the evidence.
- Raw retrieval on its own has lower utilization: RAW-RAG has the highest coverage
  but not the highest conditional utilization (84.43% on MAB vs 89.71% best).
- Cost: no write-time LLM is cheap, but read-time agentic search costs turns and
  latency; ReFind's search loop is not free, and LongMemOS read latency is
  ~5 ms P95 only because retrieval is deterministic.
- Evaluation caveat: leaderboard rows for "raw" systems are often run under
  different budgets and prompts (2612.25039).

## Applicability to Rebar

Rebar already has the right substrate instinct. The concrete organs are:

1. **`record` store:** every observation verbatim, immutable, with id, timestamp,
   scope, source, digest. This is the only source of truth; derived views carry
   `derived_from` pointers.
2. **Index organs beside it:** lexical (BM25), embedding (optional), entity,
   temporal, event, graph. Each index is rebuildable from records.
3. **`view` builder:** at query time, select/compare/pack into a bounded View;
   label each item with its provenance and lifecycle role.
4. **Rule:** no organ may delete or rewrite a record; only an explicit lifecycle
   operation may (finding 02).
5. **Fusion:** raw-record evidence and derived-index evidence are separate
   channels fused with explicit weights, so an index miss cannot hide a record.

## Expected gain and risk

- **Expected gain:** protects against the dominant long-horizon failure
  (information discarded before the question was known) and makes later
  improvements (better reader, better index) possible without re-ingestion.
  Proxiima shows reader upgrades transfer over a frozen Fact store.
- **Risk:** raw records blow the context budget. Mitigation is the packed View
  with explicit budgets, not write-time deletion. Storage growth is real but
  cheap relative to model calls.
- **What would falsify it:** a controlled experiment where an irreversible
  write-time transform beats the same system with raw records retained at equal
  read budget. The current evidence points the other way (finding 04).
