# Commands, exits and environment

Worktree `/data/agent-work/wt-test-lme-captsr`, branch `research/cap-tsr-lme`,
base commit `2625118d7146882b73b45b7f593be18d81f05fb4`. No push, no main edit,
no restart. `TMPDIR=/data/agent-work/tmp` for every run.

Environment: Python 3.14.10, numpy 2.5.5; no sklearn, scipy or lightgbm
(so the ranker is numpy). 16 CPUs, CPU only, no model server, no GPU. The host
load average was 34-92 during the runs (other agents on the same machine), so
wall times are contention-dominated and are recorded as measured.

## Setup

```
git worktree add /data/agent-work/wt-test-lme-captsr -b research/cap-tsr-lme HEAD   # exit 0
```

## 1. Pool generation (base + CAP), saved rows and full-pool feature cache

```
cd /data/agent-work/wt-test-lme-captsr
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/poolgen.py \
    --out research/testing/lme/cap-tsr/pool_summary.json
# exit 0   real 12m46.676s   user 5m55.772s   sys 3.040s
```

Writes `rows_base.jsonl.gz` (32,281 rows), `rows_cap.jsonl.gz` (32,311 rows),
`pool_summary.json`, and `$TMPDIR/cap-tsr-cache/pool_{base,cap}.npz` +
`pool_{base,cap}_meta.json` (full pool: 921,831 / 922,736 candidates x 22
features; the npz cache is regenerable and not committed).

## 2. TSR runs (leave-one-type-out and case heldout, 300 epochs)

Run in this order; every exit is 0.

```
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag base --label em --perm --out .../tsr_base_em.json      # exit 0
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag base --label judge     --out .../tsr_base_judge.json  # exit 0
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag cap  --label em        --out .../tsr_cap_em.json     # exit 0
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag cap  --label judge     --out .../tsr_cap_judge.json  # exit 0
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/cap_analysis.py --out .../cap_results.json                        # exit 0
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/aggregate.py > .../tables.md                                      # exit 0
```

Chain timestamps: `START 2026-12-21T02:31:08-03:00`, `POOL_DONE 02:40:50`,
`CHAIN_DONE 03:06:22`.

Additional controls (all exit 0):

```
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag base --label em --masks cert_shuffled,all,cert_only --out .../tsr_base_em_certshuf.json
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag cap  --label em --masks cert_shuffled,all,cert_only --out .../tsr_cap_em_certshuf.json
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag base --label em --loss pairwise --masks all,cert_only --out .../tsr_base_em_pairwise.json
TMPDIR=/data/agent-work/tmp python3 research/testing/lme/cap-tsr/tsr.py --tag cap  --label em --loss pairwise --masks all,cert_only --out .../tsr_cap_em_pairwise.json
```

`run.sh` replays steps 1-2 end to end:
`TMPDIR=/data/agent-work/tmp bash research/testing/lme/cap-tsr/run.sh`.

## Inputs read

- `/data/longmemeval/data/longmemeval_oracle.json` sha256
  `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`.
- Saved judge rows `research/lme_llm_judge/results_pass1.json` (120 rows, used
  for method context only: the local judge agrees 85.8%, kappa .717, with the
  independent judge on those 120 system answers - from the saved
  `research/testing/super-memory/pcr/independent_judge_agreement_120.json`).
- Base generator `research/prototypes/super-gap-lme-formation/frb.py` at the
  base commit (copied to `poolgen.py`; base views unchanged).

No LME training, no test-answer lookup, no change to the LME scorer
(`tool_system/longmemeval_run.py`, `tool_system/lme_judge.py` are read-only
imports).
