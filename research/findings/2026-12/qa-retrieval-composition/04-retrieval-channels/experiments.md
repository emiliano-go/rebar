# Experiment plan

## Purpose

Measure the marginal recall and answer value of adding a token-level channel and an entity-link channel to Rebar's existing hybrid retrieval.

## Design

- **Data:** LME-S dev (500), split by conversation into 250/250; frozen front-end.
- **Conditions:** (A) current {dense, BM25} RRF; (B) + token-state sparse matching (fallback floor 64, alpha 0.5); (C) + entity-link chronological expansion (one hop); (D) B+C; (E) B with SQ4 index.
- **Metrics:** R@5/10, complete-evidence survival, EM, judge, index size, p50/p95 latency, tokens.
- **Controls:** same encoder and candidates; fuse by per-query z-score as in 2610.13277; cluster bootstrap; two judges on a 100-case sample.
- **Leakage:** fusion weights and channel hyperparameters chosen on dev; no test exposure; token index built from Rebar's own archive only.

## CPU feasibility

Token indexing and HNSW search run on CPU (the paper reports 29 ms/query at 153 MiB for LoCoMo). Rebar's archive is larger, so start with a 10k-section subset and SQ4.

## Falsifiable prediction

If Rebar's coverage is binding, (B) raises LME R@10 by >10 points and EM by >=2; (C) raises recall less and EM not at all (consistent with 2608.27925); (D) is not better than (B) on EM.
