# Experiment plan

## Purpose

Measure the answer gain from reader-view compilation with retrieval held fixed.

## Design

- **Data:** 200 LME-S dev cases with Rebar's current evidence set frozen (same tokens, varied presentation), stratified by category.
- **Conditions:** (A) raw turns chronological; (B) per-source claim bundles; (C) distilled summary only; (D) summary + source IDs; (E) B + per-message dates; (F) E + standing-rules block; (G) B with evidence shuffled (order control).
- **Metrics:** EM, judge, citation/source-attribution accuracy, answer-in-evidence rate, tokens.
- **Controls:** identical evidence sets across arms; same reader; fixed prompt skeleton; two judges; cluster bootstrap.
- **Leakage:** templates written generically; no LME-specific instructions; no test cases.

## Cheap pre-check (CPU)

Token accounting and a deterministic check of whether each rendered claim keeps its source ID and date: a pure string/schema audit of the compiler output. This catches provenance loss before any model run.

## Falsifiable prediction

If presentation is binding, B and F beat A by >5 judge points at equal tokens while C loses citation accuracy; if not, all arms tie and the wall is elsewhere.
