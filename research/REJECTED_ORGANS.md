# Rejected retrieval and memory organs

Status: research record, not production. These four mechanisms were built,
measured and not promoted. On 2026-12-19 they were removed from production
code under the owner directive that rejected mechanisms are research only.
The implementation is retained in git history at `81efdb8b` (the last commit
before removal); this note keeps the evidence and the pointers.

| Organ | Production files (before removal) | Gate | Decided |
|---|---|---|---|
| Entity-passage PPR channel | `organ-rs/src/ppr.rs`, `organ-rs/src/archive_ppr.rs` | `REBAR_PPR*` | not promoted; off by default |
| Round-level indexing | `organ-rs/src/rounds.rs` | `REBAR_ROUNDS*` | not promoted; off by default |
| Salience | `organ-rs/src/salience.rs` | `ORG_SALIENCE*` | not promoted; off by default |
| Sleep-time consolidation / cards | `organ-rs/src/consolidation.rs` | `ORG_CONSOLIDATE*` | not promoted; manual pass only |

## Entity-passage PPR

A seventh RRF channel: sections and entity keys form a bipartite graph, the
query's entities seed a personalized PageRank (damping 0.85, L1 tolerance
1e-6, HippoRAG node specificity `1/degree`), and section mass becomes an RRF
contribution. Per-shard graphs persisted as `index/ppr-<nn>.bin`.

Why it stayed research: it is a ranking aid, not a recall guarantee. Entity
extraction is heuristic (no NER model), the merged cross-shard view is capped
by an edge budget, and the channel was never on by default. The isolated
prototype (`EntityPassageGraph` in `memory_organs.rs`) walked a 20k-section
synthetic graph with 100 seeds and 20 iterations in under 500 ms; that shows
the walk is affordable, not that it improves answers. Load/rebuild counters
were per process.

## Round-level indexing

A derived layer over the archive: sections grouped into conversation rounds,
deterministic key/fact postings, time-aware query expansion and neighbour
rounds under a byte budget, persisted as `index/rounds.bin`.

Measured evidence (500 LongMemEval oracle cases, paired on one daemon,
k = 10): session recall 1.000 for both section and round search; turn recall
0.521 (sections) to 0.960 (rounds); round precision 1.000; 1.5 neighbour
rounds (3.7 KB) added per case with 0.17 refused by the byte budget. At k = 3,
turn recall 0.183 to 0.653 with session recall 0.979 for both. Neighbour
budget curve (100-case sample): 512 B gives turn recall 0.881 with 1.39
rounds refused, 4 KiB gives 0.920 with 0.83, 16 KiB gives 0.960 with 0.17.
Median query latency 1.5 ms (3.9 ms loaded), sidecar build 67-162 ms, daemon
peak RSS 6 MB. With the layer off, the held-out `qa_bench` comparison was
unchanged: 85 cases, EM 0.1807 to 0.1807, zero field flips.

Why it stayed research: the gain is in turn granularity, not session recall,
and the layer adds a second index and its own rules/format migration to
maintain. The measurement harness is archived at
`research/scripts/lme_rounds_eval.py`; it targets the removed organ, so
running it again needs `rounds.rs` recovered from history.

## Salience

Owner-scoped per-section access evidence (`last_access`, saturating
`accesses`, bounded `strength`, kind-prior `importance`, `pinned`) persisted
in `salience.json`. It multiplied already-fused RRF keys by at most
`1 + beta`, with beta clamped to `[0, 0.1]`.

Why it stayed research: by construction it can only break a near-tie; it can
never introduce a section that no channel retrieved. It also learns only from
what one archive returned, so a one-shot question gains nothing and evidence
does not transfer between owners.

## Sleep-time consolidation and cards

An offline pass that merges duplicate sections by normalized text, clusters
sections by shared entities with Jaccard-weighted label propagation, and
writes dated community cards made of verbatim excerpts into
`consolidation.json`. Caps: 2000 cards per owner, 2048 bytes per card.

Why it stayed research: cards are a digest, not a retrieval channel;
nothing in the answer path consulted them unless a caller explicitly asked.
The daemon could arm the pass at startup (`ORG_CONSOLIDATE=1`), which paid
work before the first query with no measured answer gain.

## Removed production surface

- Rust modules: `ppr.rs`, `archive_ppr.rs`, `rounds.rs`, `salience.rs`,
  `consolidation.rs`; the PPR prototype in `memory_organs.rs`.
- CLI verbs: `ppr`, `ppr-info`, `ppr-rebuild`, `rounds-info`,
  `rounds-rebuild`, `rounds-search`, `salience`, `consolidate`, `cards`,
  and `search --rounds`.
- Daemon ops: `ppr_info`, `ppr_rebuild`, `ppr_search`, `rounds`,
  `salience_*`, `consolidate`, `consolidation_stats`, `cards`,
  `consolidation_flush`.
- Python adapter methods in `organ/consumer/rust_organ.py`: `ppr_info`,
  `ppr_rebuild`, `ppr_search`, `rounds_info`, `rounds_search`.
- Sidecars: `index/ppr-<nn>.bin`, `index/rounds.bin`, `salience.json`,
  `consolidation.json`.
- Env vars: `REBAR_PPR*`, `REBAR_ROUNDS*`, `ORG_SALIENCE*`,
  `ORG_CONSOLIDATE*`.
- The PPR RRF channel bit (64) and the salience ranking multiplier.
