# AAP test run: commands, exit codes, artifacts

Date 2026-12-20.  Base: current `main` (`6e5ba6c4` when the worktree was
created).  No pushes, no main edits, no restarts, no model server, no GPU,
no API judge.

## Setup

| # | command | exit |
|---|---|---|
| 1 | `git worktree add -b research/supermem-aap /data/agent-work/wt-test-supermem-aap HEAD` | 0 |

Worktree `/data/agent-work/wt-test-supermem-aap`, branch
`research/supermem-aap`.  Rust artifacts are the main checkout's CPU
builds, passed by env var (nothing is built or restarted here):

```
REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
REBAR_ORGAN_RS_BIN=/home/eclipse/Documents/GitHub/rebar/organ-rs/target/release/rebar-organ
TMPDIR=/data/agent-work/tmp
```

## Pool collection (real engine, real saved LME cases)

Four disjoint shards, serial inside each shard so every case's multi-view
trace lands in its own file:

```
for s in 0 1 2 3; do
  python3 research/testing/super-memory/aap/collect_pools.py \
    --work /data/agent-work/tmp/aap_pools_full/shard$s \
    --shard $s --shards 4 --seed 0 &
done
wait
```

Exit 0 for the job; 500 rows collected (125 per shard), 500 per-case trace
files, 493 cases with at least one trace line.  Scratch data is 198 MB and
stays under `/data/agent-work/tmp/aap_pools_full` (not committed).

## Policy unit gates

| # | command | exit |
|---|---|---|
| 2 | `python3 tool_system/aap_policy_test.py` | 0 (10 passed, 0 failed) |

## Evaluation

| # | command | exit |
|---|---|---|
| 3 | `python3 research/testing/super-memory/aap/evaluate_aap.py --work /data/agent-work/tmp/aap_pools_full --out research/testing/super-memory/aap --ablations` | 0 |

Artifacts in this directory:

- `AAP_REPORT.md`: headline, heldout, per-action focus, controls, ablations,
  independent-judge cross-check, residual.
- `AAP_ABLATIONS.md`: the action ablation table alone.
- `aap_results.json`: every per-row forced/organ/AAP answer, EM/F1/judge,
  utilities, and the policy decision.

## Leakage

- The policy input is the question plus the engine's trace (`base`,
  `base_status`, candidates with view/value/authority/confidence/support/
  slots/verdict/span).  It has no row parameter and never reads the gold
  answer, EM/F1, `contains_gold`, `answer_session_ids` or a judge label.
- `leak_check` mutates all of those row fields to a sentinel and re-runs the
  policy: 493 rows checked, 0 decisions changed.
- `shuffle_check` permutes each pool's candidate order: 493 rows checked,
  0 decisions changed.
- No LongMemEval case was used for training; no answer was looked up; the
  scorer was not edited (EM/F1 come from `longmemeval_run.em_f1`, the judge
  from the unmodified `lme_judge` local proxy).

## Residual

- The local judge is the deterministic conservative proxy, not the
  official gpt-4o judge and not the independent 120-case judge.  New
  qualified/updated strings cannot be re-judged by either without an LLM,
  so their judge columns are proxy-only; the independent table only says
  which base answers AAP changed.
- Masked/shuffled session variants were not re-run: the collected pools are
  baseline rows only.
- Seven cases produced no trace (the engine answered or abstained before the
  multi-view consumer): all have forced EM 0, one is an abstention case.
- Thresholds are tuned on dev (415 rows); the heldout table (85 rows) is the
  honest estimate.
