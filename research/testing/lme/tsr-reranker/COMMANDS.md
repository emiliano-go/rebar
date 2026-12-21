# Commands, exits and environment

Worktree `/data/agent-work/wt-test-lme-reranker`, branch
`research/tsr-reranker-lme`, base `917d4c51` (`research/cap-tsr-lme`). No push,
no main edit, no restart. `TMPDIR=/data/agent-work/tmp` for every run.

Environment: Python 3.14.10, numpy 2.5.5 (no sklearn/scipy/lightgbm/torch); 16
CPUs, CPU only, no model server, no GPU. Host load average was 20-28 during the
runs (other agents on the same machine), so wall times are contention-bound.

## Setup

```
git worktree add /data/agent-work/wt-test-lme-reranker -b research/tsr-reranker-lme 917d4c51   # exit 0
```

Input cache (not regenerated here, read-only):

```
/data/agent-work/tmp/cap-tsr-cache/pool_base.npz  pool_base_meta.json
/data/agent-work/tmp/cap-tsr-cache/pool_cap.npz   pool_cap_meta.json
```

These were written by `research/testing/lme/cap-tsr/poolgen.py` in the CAP/TSR
worktree (exit 0 there, ~12m46s); they hold the full 921,831 / 922,736 candidate
pools with all 22 features and the EM/judge labels. Regenerate with:

```
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/poolgen.py --out research/testing/lme/cap-tsr/pool_summary.json
```

Underlying data `/data/longmemeval/data/longmemeval_oracle.json`, sha256
`821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`.

## Smoke test (small synthetic pool cache, checks plumbing only)

```
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/tsr-reranker/rerank.py \
    --tag fake --label em --stage1 prior --ks 5 --heldout-k 5
# exit 0
```

The `pool_fake` cache (120 cases, 6000 candidates, 6 synthetic types) is a
plumbing fixture; its numbers mean nothing.

## Measured runs (all exit 0)

Each run writes `rr_<name>.json` and `rr_<name>.log` in this directory. Replay
everything with `TMPDIR=/data/agent-work/tmp bash research/testing/lme/tsr-reranker/run.sh`.

```
R=research/testing/lme/tsr-reranker
python3 $R/rerank.py --tag base --label em    --stage1 cert  --ks 10,25,50 --heldout-k 25 --out $R/rr_base_em_cert.json       # exit 0
python3 $R/rerank.py --tag base --label em    --stage1 cert  --ks 5       --heldout-k 5  --out $R/rr_base_em_cert_k5.json    # exit 0
python3 $R/rerank.py --tag base --label em    --stage1 prior --ks 10,25   --heldout-k 25 --out $R/rr_base_em_prior.json      # exit 0
python3 $R/rerank.py --tag base --label em    --stage1 prior --ks 5       --heldout-k 5  --out $R/rr_base_em_prior_k5.json   # exit 0
python3 $R/rerank.py --tag base --label judge --stage1 cert  --ks 10,25   --heldout-k 25 --out $R/rr_base_judge_cert.json    # exit 0
python3 $R/rerank.py --tag base --label judge --stage1 cert  --ks 5       --heldout-k 5  --out $R/rr_base_judge_cert_k5.json # exit 0
python3 $R/rerank.py --tag base --label judge --stage1 prior --ks 10,25   --heldout-k 25 --out $R/rr_base_judge_prior.json   # exit 0
python3 $R/rerank.py --tag cap  --label em    --stage1 cert  --ks 10,25   --heldout-k 25 --out $R/rr_cap_em_cert.json       # exit 0
python3 $R/aggregate.py > $R/tables.md                                                                                       # exit 0
```

Completion times (from file mtimes, 2026-12-21): `04:17:54`, `04:18:26`,
`04:19:33`, `04:20:43`, `04:21:50`, `04:22:39`, `04:25:32`, `04:26:17`; tables
`04:27:38`. The final grid took about 10 minutes wall under load 20-28.

## Development iterations (not part of the final numbers)

- The first version re-expanded sampled pairs inside `train_pairwise`, which
  made the fake-pool smoke test take minutes; the pair cap now samples
  negatives per case and `D = X[P] - X[N]` is precomputed once (`exit 0`
  afterwards).
- For k > K, unreachable positives tied at the placeholder score were counted
  at their tie position. `ranks()` now ignores non-finite scores and the
  affected runs were rerun; all JSONs in this directory are post-fix.

## Constraints honoured

CPU only, numpy only, no model server, no GPU; no LME training-data change, no
test-answer lookup, no scorer edit (`tool_system/longmemeval_run.py`,
`tool_system/lme_judge.py` untouched); no push, no main edit, no restart.
