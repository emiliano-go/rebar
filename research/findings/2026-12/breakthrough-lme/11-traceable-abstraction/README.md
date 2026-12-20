# Abstraction helps only when it stays expandable

## Claim

Abstraction is how memory scales, and it is also how memory loses the detail that
answers the question. The systems that gain from abstraction keep every abstract
record *indexed to concrete values* and *expandable back to source*: the
abstraction is a retrieval key and a consolidation unit, not a replacement for
the evidence. Rebar's imprints and merges are abstractions; the design
constraint should be that each one carries a specificity anchor and a source
pointer, and that the raw record remains recoverable.

## Mechanism

- Harmonic representation: primary abstractions index concrete memory values
  and consolidate related updates, while cue anchors expand access across
  aspects. Standard RAG and KG memory emerge as special cases (Memora).
- Hierarchical agglomerative memory: a basic layer of raw memory and a
  high-level abstract layer whose entries remain *traceable* to the basic
  memories they agglomerate, both as structured semantic graphs (Mandol).
- Raw evidence retention: evolved memory programs keep raw conversations
  retrievable because extraction omits details; summaries and structured records
  gain less than raw at fixed context (MAPE, 2611.03930).
- Verbatim substrate: preserving observations verbatim and linking conclusions
  to evidence beats synthesis when the question is factual; session summaries
  used only to locate source turns gave no reliable advantage (Substrate).
- Abstraction operators can be explicit and chosen by policy: Abstract,
  Refine, Bridge, Reframe, each with a different compression/reorganization
  effect (EvoDisco).
- The survey view: the field moves from storage to reflection to experience,
  where cross-trajectory abstraction is the frontier - and the open risk is
  exactly losing provenance (agent-memory survey).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2602.03315 Memora | ICML 2026; abstraction indexes concrete values + cue anchors; new state of the art on LoCoMo and LongMemEval. |
| 2606.29778 Mandol | Basic + abstract layers as traceable semantic graphs; best overall accuracy among representative agent-memory systems, with 5.4x retrieval and 4.8x insertion speedup at 10 QPS. |
| 2611.17068 MAPE | Raw-conversation retention is one of two recurring patterns; up to +12 absolute at 35% cost. |
| 2611.03930 | At fixed total context, task-blind summaries and structured records yield smaller gains than raw memories; mean paired reward gain +0.33 for answer-bearing pairs. |
| 2612.28614 Substrate | Session summaries only to locate turns: no reliable advantage over searching facts directly; judge alone shifts 2.0-8.4 points. |
| 2611.22102 EvoDisco | Four semantic operators selected by a learned policy; ALFWorld +8.8 online / +12.9 frozen transfer over MemP. |

## Recurring pattern and effect sizes

- Abstraction + anchors: SOTA claims on both memory benchmarks (Memora,
  Mandol).
- Raw retention at fixed context: consistently >= abstract-only in the utility
  studies.
- Summary-as-locator: no reliable gain, but summaries as the retrieval key are
  the useful part.

## Contradictions and limits

- "SOTA on LoCoMo/LME" claims from memory-system papers are usually
  self-reported with different readers and judges; they do not compare to the
  reader-only ladder in finding 12.
- Mandol and Memora require LLM-based construction; Rebar's ingest is
  deterministic.
- Abstraction can be actively harmful when it is lossy and unrecoverable; the
  utility studies show the average, not every case.

## Transfer to Rebar

**Organ:** a `traceable` invariant on memory writes. Every imprint/merge/abstract record stores:

1. `source_ids`: the concrete records it came from;
2. `anchor`: the specific value(s) it indexes (date, entity, amount, preference item);
3. `expand()`: a deterministic way to recover the source text;
4. `confidence` and `supersedes`.

A read may use the abstraction for ranking, but the answer must be emitted from an expanded source span (or from a value re-verified against one). Add an audit: for a sample of abstract records, expand and check that the anchor value still appears; report the anchor-survival rate.

**Expected effect:** prevents the "summary drift" failure where the abstract memory says something plausible that the source does not support. Cheap and CPU-only.

**Risks:** storage and bookkeeping overhead; stale source pointers after forget/delete must be scrubbed (Rebar already handles deletion).
