# Raw evidence plus strong retrieval is a hard baseline; construction must earn its cost

## Claim

Across four independent evaluations, ingesting raw conversational turns and
retrieving them with a strong retriever/reranker matches or beats elaborate
memory construction (fact extraction, summarization, graph synthesis,
supersession) on standard memory benchmarks, while construction adds cost and
irreversible information loss. Explicit state mutation is rare and often
unhelpful. Construction pays only in a narrow regime: tight answering-token
budgets or tasks that need an interface between retrieval and generation.

## Mechanism

- Extraction/summarization discards dates, phrasing, relations and assistant
  turns; later retrieval cannot recover them.
- "Memory systems" often differ mainly in retrieval depth, reranking and chunking,
  which a naive baseline can also have.
- Raw history preserves dependency paths (values + order + relations), not just
  answer values.
- Mutations (UPDATE/DELETE) are a small fraction of write decisions and often
  duplicate or malformed; append-only is safer.

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2610.30755 Raw-RAG | First among memory systems in 6/7 benchmark-model settings on LoCoMo, LongMemEval, MEME, MemoryAgentBench (+0.13 to +5.53). Atomic-fact extraction -19.62 points (test-time learning 47.68 -> 15.37), summary augmentation -5.81, graph expansion -5.78. Mem0 UPDATE+DELETE = 4.39% (LoCoMo) / 2.46% (LME) of write decisions, effective 1.90% / 1.34%; ADD/NONE raises LoCoMo 67.36 -> 69.42. Complete-store oracle still 7.58-29.38 below raw evidence. |
| 2607.29104 Reproducing LightMem | Retriever swap over a fixed store: 58.1% -> 75.5%. At matched depth Naive RAG generally higher; LightMem better only under tight answering-token budgets; oracle-reference suggests construction omits answer-relevant information. |
| 2611.22179 RAG in a Trenchcoat | Minimal Bridge (hybrid BM25+cosine, chained notes) at parity with SOTA on LME-S/BEAM, +5.7/+6.3 on EverMemBench, 5-7K tokens. |
| 2608.30508 UtilMem | Compression-heavy systems: Mem0 17.3 NR / 98.3 DR, Mem0+Graph 18.9/97.8, A-MEM 56.0/54.4; NaiveRAG variants cluster 58.9-59.3 NR. |
| 2611.03930 Task-conditioned utility | At fixed total context, tested summaries and structured records gain less than Raw; answer-bearing memory pairs gain +0.33 reward over matched controls; no measurable effect on SWE/SciCode even for raw. |
| 2612.28614 Substrate | On LoCoMo, verbatim retrieval 83.57% (20 turns) vs full captioned transcript 75.06% (different prompts); prompt 40,620 -> 2,274 tokens; session summaries used only to locate source turns gave no reliable advantage. |

## Recurring pattern and effect sizes

- Construction vs raw at equal reader: as low as -19.6 points; Raw-RAG's lead over the strongest memory system is +0.13 to +5.53. Construction is positive only under token pressure.
- Retriever choice: 17.4 points (58.1 -> 75.5), larger than most construction effects.
- Mutation audit: 1.3-4.4% of decisions, with append-only equal or better.

## Contradictions and limits

- LightMem can win on context efficiency; MemOS-style systems sometimes win on specific categories. The claim is about accuracy at matched reader, not about every possible benefit.
- Raw memory is expensive in storage and privacy; construction may be justified for cost, deletion, or latency.
- Benchmarks may under-reward what construction enables (see finding 01 and the probe results in 2611.22179).

## Transfer to Rebar

**Decision, not organ:** keep the archive append-only and verbatim (turns with dates); do selection/compilation at query time; treat extraction/summarization as an optional compression layer that must beat raw retrieval at matched tokens. Preserve provenance for deletion.

**Expected LME effect:** avoids losses on answer reading/extraction and temporal detail; expect neutral-to-positive EM with lower build cost. **BFCL:** raw tool schemas and docs.

**Risks:** storage growth, privacy/deletion obligations, and slower retrieval over raw history.
