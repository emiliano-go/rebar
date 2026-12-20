# Experiment plan

## Ran now (CPU, real corpus)

`/tmp/scan/exp_source_norm.py` (kept out of the product tree): BM25 over 1,496
sections of the 38 fetched papers, 200 queries, multi-evidence gold. Results in
README. Command: `python3 /tmp/scan/exp_source_norm.py`. Runtime < 1 min.

## Product experiment

- **Data:** LME-S dev, 500 cases; split by conversation. Gold session/turn annotations define source units (session) and item units (turn).
- **Conditions:** (A) current packing; (B) source dedupe + cap 2; (C) source dedupe + cap 3; (D) source-max round-robin; (E) D + complementary scheduler. Same retriever and reader for all.
- **Metrics:** session recall, turn recall, complete-evidence survival, EM/judge, packed tokens, abstention on unanswerable.
- **Controls:** fixed retriever, fixed reader, cluster bootstrap by question type; two judges on a 100-case sample.
- **Leakage:** cap and scheduler tuned on dev only; no test data; no training on LME.

## Falsifiable prediction

If aliasing is high in Rebar's pools (measure: distinct sources in top-k), caps
2-3 raise session recall at equal tokens without lowering EM; source-max
collapse lowers EM on questions whose gold needs several turns from one session.
