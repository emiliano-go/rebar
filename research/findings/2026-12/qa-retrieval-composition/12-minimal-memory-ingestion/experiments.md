# Experiment plan

## Purpose

Decide whether any memory-construction layer earns its keep over raw-turn retrieval in Rebar at matched tokens and reader.

## Design

- **Data:** LME-S dev 500, split by conversation; identical retriever/reranker for all arms where possible.
- **Conditions:** (A) raw turns + dates; (B) summaries; (C) atomic facts; (D) raw + summary (two-tier); (E) raw + supersession/update chain only; (F) raw with append-only vs mutation policy.
- **Metrics:** EM, judge, category accuracy, tokens at answer time, build tokens/time, and a preservation metric (fraction of gold answer strings/dates still present in memory).
- **Controls:** same reader and judge; matched answering-token budget and also unconstrained; cluster bootstrap.
- **Leakage:** transformations are generic; no LME-specific extraction prompts; dev-only decisions.

## Cheap pre-check (CPU)

For each transformation, compute deterministic preservation: fraction of gold answer spans and dates that survive verbatim in the transformed memory, and token compression ratio. This can be run on saved memory dumps without any model call and predicts where loss will occur.

## Falsifiable prediction

If construction is lossy without compensating structure, A matches or beats B/C at equal tokens and preservation correlates with EM; if construction helps under pressure, B/C win only at the tightest answering budget.
