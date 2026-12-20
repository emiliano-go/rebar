# Experiment plan

## Purpose

Test whether requirement decomposition + one expansion round beats iterative query rewriting on Rebar's LME multi-hop/temporal slices.

## Design

- **Data:** LME-S dev 500, split by conversation; multi-hop, temporal and preference categories reported separately.
- **Conditions:** (A) original query; (B) one LLM rewrite; (C) 3-round iterative rewrite; (D) decompose into 1-4 requirements + per-requirement retrieval + provenance audit + one expansion; (E) D without the audit; (F) D + set selector.
- **Front-end:** identical retriever and pool size for all conditions.
- **Metrics:** discovery recall (any gold turn in pool), complete-set survival, EM, judge, tokens/LLM calls.
- **Controls:** same reader and judge; cluster bootstrap; two judges on 100 cases; fixed prompt templates.
- **Leakage:** decomposition prompts and examples developed on synthetic multi-hop conversations; no LME test data; any threshold on dev only.

## Cheap pre-check

Measure vocabulary mismatch on Rebar's own archive: fraction of answer-bearing turns that share zero content words with the question. This is deterministic and needs no model; it bounds how much expansion can help (EviCover reports 63.3%).

## Falsifiable prediction

If discovery is binding, D improves completion over A by >10 points at similar token cost and B/C do not; if selection is binding, F improves and D does not.
