# End-to-end 100-case path: speed

Branch `lme/multiview-speed-e2e`, worktree
`/data/agent-work/wt-multiview-speed-e2e`, branched from `lme/multiview-speed`
(`2bf924c8`, the organ speed work). CPU only, no model server,
`TMPDIR=/data/agent-work/tmp`. Dataset
`/data/longmemeval/data/longmemeval_oracle.json`; harness
`tool_system/qa_bench.py --judge local`. No answer lookup, no training, no
scorer edits; `REBAR_MULTIVIEW` stays opt-in.

## Verdict

**The 100-case 8-worker run went from 52.5 s to 26.1 s mean (2.01x wall,
2.03x CPU), and the <=27.8 s target is met on the mean (2 of 3 paired runs
below it; 28.0 / 25.7 / 24.7).** The <=1.5 s per-case median target is not
met: 2.91 s -> 1.73 s (mean of three). Accuracy is preserved within noise on
the full 500: base EM .2596 -> .2617, judge .3553 -> .3596; with
`REBAR_MULTIVIEW=1` EM .2638, judge .3638.

Two changes, both in the measurement harness around the product:

1. `qa_bench._exec`: **worker reuse** (`REBAR_LME_POOL`, default `reuse`).
   One interpreter per worker instead of one per case; `spawn` and
   `forkserver` stay selectable. Rows are identical to `spawn` on 100 cases
   (two rounds, 0 diffs); CPU 233 -> 197 s per 100 cases (-14%).
2. `longmemeval_run.run_case`: **one base date per case**
   (`REBAR_LME_SINGLE_DATE`, default on). The harness used to restart the tool
   server for every session date (2.3 starts per case); now every turn of a
   case runs against the question date, so one server serves ingest, all
   teaching turns and the question. Session dates still reach the archive in
   the document headers and stay in `row["session_dates"]`. 100 cases:
   wall 40.1 / 41.3 -> 21.6 / 24.2 s, CPU 223.6 / 222.9 -> 123.7 / 124.5 s.

Why (2) is worth much more than the server-start line: each date switch kills
the server, so the next call pays a fresh interpreter, imports, archive open
and docs index, and drops every warm cache (`_RX_CACHE`, docs index, ledger).
Pinning one date keeps all of it warm across the whole case.

## Paired 100-case measurement (8 workers, base arm)

`bench_cpu.py` runs qa_bench as a child and reports wall plus whole-tree CPU
(RUSAGE_CHILDREN covers workers and their tool-server grandchildren), which is
the load-independent comparison. Three rounds, alternating arms.

| round | before: spawn + per-session date | after: reuse + one date |
|---|---|---|
| 1 | 53.56 s / 204.3 s CPU | 28.52 s / 101.8 s CPU |
| 2 | 55.11 s / 206.4 s CPU | 26.47 s / 99.8 s CPU |
| 3 | 50.78 s / 199.0 s CPU | 25.09 s / 98.8 s CPU |
| mean | **53.15 s / 203.2 s** | **26.69 s / 100.1 s** |

**2.0x wall, 2.0x CPU, consistently in every round.** Host load still moves
absolute numbers (the same code spans 50.8-55.1 s before and 24.7-28.8 s
after), so the paired ratio is the claim.

Per-case distribution from the qa_bench reports (`runs/mv-final-*.json`):

| arm | elapsed | median | p95 | sum latency | EM | median RSS |
|---|---|---|---|---|---|---|
| before 1 | 52.8 | 2.88 | 7.29 | 360 | .2917 | 58.2 MB |
| before 2 | 54.4 | 3.14 | 6.89 | 380 | .2917 | 58.1 MB |
| before 3 | 50.3 | 2.71 | 6.60 | 342 | .2917 | 58.1 MB |
| after 1 | 28.0 | 1.85 | 3.79 | 206 | .2917 | 58.2 MB |
| after 2 | 25.7 | 1.74 | 3.67 | 192 | .2917 | 58.1 MB |
| after 3 | 24.7 | 1.60 | 3.35 | 184 | .2917 | 58.2 MB |
| on 1 | 28.8 | 1.88 | 3.72 | 215 | .2917 | 58.2 MB |
| on 2 | 26.9 | 1.75 | 3.61 | 197 | .2917 | 58.2 MB |

`on` is `REBAR_MULTIVIEW=1` on the final harness: the organ adds nothing
measurable, as the previous branch already measured (1-3% of the path).

## Accuracy (full 500, local judge)

| arm | EM | F1 | judge (answerable) | abstain ok | avg taught | RSS |
|---|---|---|---|---|---|---|
| base, prior (`full-base.json`) | .2596 | .3476 | .3553 | 11/30 | 2.806 | 58.1 MB |
| base, one date (`full-base-single.json`) | .2617 | .3495 | .3596 | 11/30 | 2.806 | 59.6 MB |
| on, final (`full-on-final.json`) | **.2638** | **.3531** | **.3638** | 10/30 | 2.806 | 59.6 MB |

Paired: base-one-date vs prior base = 1 gain, 0 loss (EM), 2 gains 0 losses
(judge, p = 0.5). On-final vs base-one-date = 1 gain 0 loss (EM), 2 gains 0
losses (judge, p = 0.5). Teaching writes are unchanged (`avg_taught` 2.806).
The unanswerable split keeps 11/30 refusals in base and 10/30 with the organ,
the same one-refusal cost the previous branch measured.

## Tests

| command | exit | result |
|---|---|---|
| `tool_system/qa_bench_test.py` | 0 | 71 pass, 0 fail |
| `organ/consumer/multiview_test.py` | 0 | 51 tests OK |
| `organ/consumer/answer_abstain_test.py` | 0 | 0 gate(s) failed |
| `organ/consumer/verifier_test.py` | 0 | OK |
| `tool_system/doc_context_test.py` | 0 | DOC-CONTEXT-OK |
| `tool_system/ingest_folder_test.py` | 0 | 0 failure(s) |
| `tool_system/preference_consumer_test.py` | 0 | 98 passed, 0 failed |
| `tool_system/layering_test.py` | 1 | pre-existing, identical on the base worktree |
| `tool_system/injection_test.py` | 1 | environment: data root outside served roots |

## Repro commands (exit codes)

```
cd /data/agent-work/wt-multiview-speed-e2e
source research/testing/lme/multiview-speed-e2e/env.sh

# paired process-model comparison (rounds of 100 cases)
for mode in spawn reuse; do
  REBAR_LME_POOL=$mode python3 research/testing/lme/multiview-speed-e2e/bench_cpu.py \
    --tool_system/qa_bench.py --workers 8 --sample 100 --work ... --out ...   # rc=0
done

# one base date per case
REBAR_LME_POOL=reuse REBAR_LME_SINGLE_DATE=1 \
  python3 research/testing/lme/multiview-speed-e2e/bench_cpu.py \
  -- tool_system/qa_bench.py --workers 8 --sample 100 --work ... --out ...    # rc=0

# full-500 accuracy
python3 tool_system/qa_bench.py --workers 8 --judge local --work ... \
  --out research/testing/lme/multiview-speed-e2e/runs/full-base-single.json  # rc=0
REBAR_MULTIVIEW=1 python3 tool_system/qa_bench.py --workers 8 --judge local \
  --work ... --out research/testing/lme/multiview-speed-e2e/runs/full-on-final.json  # rc=0

python3 tool_system/qa_bench_test.py                                          # rc=0
```

## Residual

- Median 1.73 s misses the 1.5 s target. The remaining per-case cost is the
  question path, teaching turns and docs ingest inside one warm server; none
  was optimized here.
- `REBAR_LME_SINGLE_DATE=1` dates every turn of a case at the question date.
  The full-500 EM/judge deltas are within noise (+1/+2 cases, p >= 0.25), but
  per-type EM on other data could shift; `REBAR_LME_SINGLE_DATE=0` restores the
  per-session behaviour.
- Worker reuse keeps interpreter-level caches across cases. Rows matched
  `spawn` exactly on 100 cases twice and qa_bench's "a case scores the same
  alone and beside another case" test passes, but a case that mutates
  module-level state could in principle leak into the next one;
  `REBAR_LME_POOL=spawn` restores strict isolation.
- CPU accounting is unavailable for the `forkserver` mode (workers are not
  children of qa_bench); its wall times were 32.5 / 31.1 s, between reuse and
  spawn.
