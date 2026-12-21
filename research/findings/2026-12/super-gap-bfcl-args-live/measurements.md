# Measurements - super-gap BFCL arguments/live/schema/parallel

All arms were run in `/data/agent-work/wt-super-gap-bfcl-args` with
`bfcl-eval` 2025.6.11 on the official BFCL v3 data, through
`tool_system/bfcl_official.py` (the real harness, 3.08M Rebar, CPU only,
`REBAR_DECODER=0`). Paired comparisons use the same row ids; McNemar is the
exact two-sided binomial test in `compare.py`.

Environment for every command:

```
export TMPDIR=/data/agent-work/tmp
export PYTHONPATH=$PWD:$PWD/tool_system:$PWD/core_py:$PWD/model:$PWD/research/prototypes/super-gap-bfcl-args-live
export REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
export BFCL_OFFICIAL_DATA=/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data
P=research/prototypes/super-gap-bfcl-args-live
```

## Baseline

```
/data/agent-work/bfcl-venv/bin/python tool_system/bfcl_official.py
# exit 0; summary in research/findings/2026-12/super-gap-bfcl-args-live/baseline.json
```

non_live 37.67, live 46.29, multi_turn 0.00, overall 27.99; simple 59.00,
multiple 48.00, parallel 7.50, parallel_multiple 5.00, java 16.00,
javascript 26.00, live_simple 18.22, live_multiple 18.33, live_parallel 0.00,
live_parallel_multiple 4.17, live_relevance 27.78, irrelevance 94.17,
live_irrelevance 90.25.

## Arms (each command exits 0)

```
python $P/run_gap.py --category <cat> --layers <layers> --out $P/arm-<name>.json
python $P/compare.py research/findings/2026-12/super-gap-bfcl-args-live/baseline.json \
    $P/arm-<name>.json --category <cat>
```

| arm file | category | layers | score | baseline | gained/lost | p |
|---|---|---|---|---|---|---|
| arm-simple-merge.json | simple | merge | 61.25% | 59.00% | 9/0 | 0.0039 |
| arm-simple-mergecoerce.json | simple | merge,coerce | 61.50% | 59.00% | 10/0 | 0.0020 |
| arm-simple-coerce.json | simple | coerce | 59.25% | 59.00% | 1/0 | 1.0 |
| arm-simple-canon-cur.json | simple | canon (currency) | 59.00% | 59.00% | 0/0 | 1.0 |
| arm-simple-fallback.json | simple | fallback | 58.50% | 59.00% | 0/2 | 0.5 |
| arm-simple-vote.json | simple | vote | 58.50% | 59.00% | 0/2 | 0.5 |
| arm-simple-snap.json | simple | snap | 52.75% | 59.00% | 1/26 | <1e-4 |
| arm-simple-prov.json | simple | provenance | 38.25% | 59.00% | 0/83 | <1e-4 |
| arm-multiple-merge.json | multiple | merge | 49.50% | 48.00% | 3/0 | 0.25 |
| arm-multiple-vote.json | multiple | vote | 47.50% | 48.00% | 1/2 | 1.0 |
| arm-multiple-snap.json | multiple | snap | 43.50% | 48.00% | 0/9 | 0.0039 |
| arm-java-merge.json | java | merge | 16.00% | 16.00% | 0/0 | - |
| arm-javascript-merge.json | javascript | merge | 26.00% | 26.00% | 0/0 | - |
| arm-live_simple-merge.json | live_simple | merge | 18.60% | 18.22% | 1/0 | 1.0 |
| arm-live_multiple-merge.json | live_multiple | merge | 18.61% | 18.33% | 3/0 | 0.25 |
| arm-lm-prune1.json | live_multiple (300) | prune k=1 | 23.67% | 23.67% | 7/7 | - |
| arm-lm-prune2.json | live_multiple (300) | prune k=2 | 23.67% | 23.67% | 3/3 | - |
| arm-lm-prune3.json | live_multiple (300) | prune k=3 | 23.67% | 23.67% | 0/0 | - |
| arm-parallel-collapse.json | parallel | collapse | 7.50% | 7.50% | 0/0 | - |
| arm-parallel-propose.json | parallel | propose | 4.50% | 7.50% | 0/6 | - |
| arm-parallel-diagcount.json | parallel | diag_count (instrument) | 8.50% | 7.50% | 2/0 | - |
| arm-parallel_multiple-collapse.json | parallel_multiple | collapse | 5.00% | 5.00% | 0/0 | - |

Held-out halves (odd-index half; even half was used while designing the rules):

| category | arm | dev delta | test delta |
|---|---|---|---|
| simple | merge | +2.00 pp (4/0) | +2.50 pp (5/0) |
| multiple | merge | 0.00 (0/0) | +3.00 pp (3/0) |
| live_multiple | merge | +0.57 pp (3/0) | 0.00 (0/0) |

## Structural analyses (no model)

```
# parallel multiset, count inference, positional pairing, argument provenance
/data/agent-work/bfcl-venv/bin/python $P/transport_probe.py   # exit 0, pure-rule probe 4%
/data/agent-work/bfcl-venv/bin/python $P/canon_probe.py       # exit 0, per-transform precision on gold
```

- `transport_probe.py`: typed mention extraction + transport with no model scores
  4.00% on parallel (8/200): the transport frame is not the bottleneck, the
  mention extraction is.
- `canon_probe.py` on gold alternatives: currency 10 good/0 bad, city-state
  65/89, date 0/27, math 0/14, time/SI 0/11.
- Parallel structure: k >= 2 in 200/200, mean 2.69, max 8; `k == max distinct`
  180/200; positional pairing monotone 137/137; right-count failures with a
  matching `(function, arg, value)` pair: 0/53.
- Gold argument provenance: 86.4-90.5% of arguments have a literal alternative
  per category; the 1751 non-literal instances split into 559 other-string,
  524 number-not-in-text, 367 city-state, 255 date-format, 46 acronym/ticker.
- live_multiple selection (1053 rows): lexical top-1 811 (77.0%), model 653
  (62.0%), disagreements 250 (rule right 135, model 75, both wrong 40).

## Notes on concurrency

The harness uses one work directory per process; `run_gap.py` now sets
`bo.WORK` from its own pid. Arms run concurrently before that fix could
corrupt each other's workdir, so only arms produced after the fix (prune,
vote, canon, diag_count) are trusted as concurrent-safe; all earlier arms were
rerun serially or are unaffected because they completed before the overlap.
