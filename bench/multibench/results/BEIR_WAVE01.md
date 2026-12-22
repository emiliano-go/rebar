# BEIR Wave 0 + Wave 1: measurements

Date: 2026-12-22. Worktree `/data/agent-work/wt-opt-beir` (branch `opt/beir`),
AMD Ryzen 7 5800X, CPU only, full BEIR test query sets, `k=100`, nDCG@10.
Prepared corpora and qrels reused from `/data/agent-work/tmp/beir_work` (16
shards) and `/data/agent-work/tmp/beir_work_1s` (one shard, for the reference).

## What changed

- `ORG_GLOBAL_FUSION` (default **on**): the BM25 channel emits corpus-wide
  scores over the routed shards instead of per-shard RRF rank deltas. The
  auxiliary channels keep RRF.
- `ORG_VARIANTS` (default `auto`): query-side cross-lingual variants are
  expanded only when the query is not confidently English.
- `ORG_BM25_B` (default 0.75), `ORG_BM25_K1` (default 1.2),
  `ORG_BM25_B_HEAD`, `ORG_W_HEAD`, `ORG_W_SECTION` expose the scoring
  constants that used to be hard-coded.
- `tool_system/beir_retrieval_run.py`: one long-lived `rebar-organ serve`
  daemon per task, `--batch`, `--engine cli|daemon|auto`, `--shards`, and
  search-only latency reported separately from archive load.

## Headline: before / after (defaults)

| Task | nDCG@10 before | nDCG@10 after | delta | search p50 before | search p50 after | search p95 after | load after |
|---|---:|---:|---:|---:|---:|---:|---:|
| SciFact | 0.4652 | **0.6743** | +0.2091 | 261.0 ms | 1.94 ms | 4.10 ms | 211 ms |
| NFCorpus | 0.2701 | **0.3212** | +0.0511 | 197.2 ms | 1.47 ms | 4.17 ms | 167 ms |
| FiQA | 0.1542 | **0.2264** | +0.0722 | 1487.9 ms | 18.51 ms | 24.73 ms | 1367 ms |
| ArguAna | 0.1963 | **0.3193** | +0.1230 | 392.4 ms | 9.79 ms | 16.66 ms | 308 ms |

"Before" is the CLI path: one process per query, so its number includes
process start and archive load. "After" is the daemon path with `no_text`
hits: `search p50/p95` is search only, `load` is the one-time archive open +
daemon handshake. Published BEIR BM25 for the same tasks is 0.665 / 0.325 /
0.236 / 0.315, so the after column is at BM25 parity (above it on two tasks).

## Ablations (nDCG@10, all four tasks)

| Configuration | SciFact | NFCorpus | FiQA | ArguAna |
|---|---:|---:|---:|---:|
| per-shard RRF, variants on, b=0.5 (before) | 0.4652 | 0.2701 | 0.1542 | 0.1963 |
| per-shard RRF, variants off, b=0.5 | 0.4577 | 0.2710 | 0.1606 | 0.1921 |
| per-shard RRF, variants on, b=0.75 | 0.4657 | 0.2701 | 0.1587 | 0.2122 |
| global score fusion, variants on, b=0.5 | 0.6634 | 0.3233 | 0.2159 | 0.2748 |
| global score fusion, variants off, b=0.5 | 0.6646 | 0.3251 | 0.2404 | 0.2849 |
| global score fusion, variants on, b=0.75 | 0.6654 | 0.3218 | 0.2054 | 0.3088 |
| global score fusion, variants off, b=0.75 | 0.6735 | 0.3232 | 0.2377 | 0.3193 |
| global score fusion, auto variants, b=0.75 (**default**) | 0.6743 | 0.3212 | 0.2264 | 0.3193 |
| one-shard archive reference (RRF, variants on, b=0.5) | 0.6591 | 0.3242 | 0.2147 | 0.2748 |
| published BM25 (BEIR paper) | 0.665 | 0.325 | 0.236 | 0.315 |

The one-shard reference reproduces the improvement plan's probe exactly
(0.659 / 0.324 / 0.215 / 0.275), and global score fusion lands on the same
numbers with 16 shards: the loss was cross-shard rank compression, not BM25.

`b=0.75` helps ArguAna strongly (+0.034 at variants on), is neutral on SciFact
and NFCorpus, and costs FiQA about 0.01 versus `b=0.5`; the mean favours 0.75.
Variants off is better on every task for these English corpora; `auto` only
captures part of it because a short query has no language evidence and keeps
the variants (a deliberate multilingual choice, see `variants_allowed`).

## Commands

```bash
cd /data/agent-work/wt-opt-beir
export BEIR_DATA=/data/agent-work/tmp/datasets BEIR_WORK=/data/agent-work/tmp/beir_work
export REBAR_ORGAN_RS_BIN=$PWD/organ-rs/target/release/rebar-organ
# before: snapshot of HEAD's binary + unmodified harness
python3 /data/agent-work/tmp/beir-baseline-run.py \
  --task scifact --task nfcorpus --task fiqa --task arguana --k 100 \
  --out /data/agent-work/tmp/beir-baseline.json
# after (defaults)
python3 tool_system/beir_retrieval_run.py \
  --task scifact --task nfcorpus --task fiqa --task arguana --k 100 \
  --out /data/agent-work/tmp/matrix/final-default.json
# one ablation row, e.g. RRF at b=0.5:
ORG_GLOBAL_FUSION=0 ORG_VARIANTS=on ORG_BM25_B=0.5 python3 tool_system/beir_retrieval_run.py ...
```

Rust: `cargo test --release` in `organ-rs` (172 lib tests + integration
suites). Python: `python3 -m pytest tests/test_beir_retrieval.py`.

## Caveats

- The host was shared with other benchmark work during the runs (load average
  around 22 on 16 threads), so absolute latencies are upper bounds; the
  before/after gap is dominated by process + archive load either way.
- The "before" latency is end-to-end and the "after" latency is search-only,
  as the improvement plan asks; `query_ms` in each result JSON keeps the
  end-to-end number for the daemon path too.
- nDCG numbers are deterministic given the archive and settings; latency is
  not.
