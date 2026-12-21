# Multi-view answer path: speed

Branch `lme/multiview-speed`, worktree `/data/agent-work/wt-multiview-speed`,
based on `lme/multiview-improve` (`7a57aff5`, the accuracy/reliability work).
CPU only, no model server, `TMPDIR=/data/agent-work/tmp`. Dataset
`/data/longmemeval/data/longmemeval_oracle.json` (500 cases: 470 answerable,
30 `_abs`), harness `tool_system/qa_bench.py --judge local`. No answer lookup,
no training, no scorer edits; `REBAR_MULTIVIEW` stays opt-in and unset is
unchanged.

## Verdict

**The organ is now ~4x cheaper by the conservative full-call measure, but the
100-case target of 27.8 s is not reachable from the multi-view organ.** The
organ was 1-3% of the answer path, so the end-to-end run does not move outside
host noise. The base arm alone measured 45.6 s (best of three 100-case runs
today), already above 27.8 s: even a zero-cost organ cannot reach the target.
The remaining cost is per-case setup, teaching, ingest and server start, which
this branch does not own.

What shipped in `organ/consumer/multiview.py`:

1. `DEFAULT_VIEWS` is the measured set `reader, aggregate, synthesis, state`
   (was 9 views). The five dropped views never supplied a correct selected answer on
   the full-500 attribution (elapsed was selected twice, both wrong).
2. The lazy gate: with the default grammar (`REBAR_MULTIVIEW=1`), the organ
   runs only when the base abstained - the case it exists for (it filled 45
   answerable abstentions in the prior full run). On the full 500, 78% of
   questions answer, so ~78% of organ calls are skipped. `all` and explicit
   view lists bypass the gate and still run exactly what they name.
3. Shared per-question caches: `demands()` is memoized (it re-ran the cue and
   asked-kind pass once per view plus once in selection) and support search
   reuses per-turn `(numbers, stems)` instead of retokenizing the archive for
   every candidate.

Measured organ time per question: **13.9 ms -> 0.67 ms of view time**
(trace, 100 cases), or **19.1 ms -> ~4.4 ms including verification/selection**
(replay: 0.93 ms on a 30-case sample where 28 of 30 answered, scaled to the
full-500 answered rate). Full-500 accuracy: **EM .2617 -> .2638**,
F1 .3511 -> .3523, judge .3596 -> .3617 (paired +2/-1, exact McNemar p = 1.0):
within noise, not a loss.

## Real-path profile (where the 100-case run actually goes)

24 stratified cases, 8 workers, MCP round trips timed inside each worker
(`prof_pool.py`, `runs/prof-8w.json`):

| stage | calls | seconds | share of MCP time |
|---|---|---|---|
| `handle:teach` | 66 | 37.85 | 55% |
| `rebar_open_session` (server start) | 56 | 10.31 | 15% |
| `handle:question` | 24 | 9.56 | 14% |
| `_docs_ingest` | 24 | 8.78 | 13% |
| `ctl_for` (ToolCtl create/close) | 88 | 2.13 | 3% |
| `handle:confirm` | 1 | 0.00 | 0% |

Wall 30.84 s for 24 cases, sum of per-case latency 72.9 s, worker self CPU
5.1 s, worker child CPU 40.0 s. The per-case latency is 3 s of which the organ
is ~14 ms; the run is limited by case setup and by host load, not by the
answer path. The same code spans 40-64 s for 100 cases across six back-to-back
runs today (`summary.elapsed_s`), a 1.6x spread with no code change, because
the host carries other work.

## In-process organ profile (per view, trace)

24 stratified cases, 8 workers, `REBAR_MULTIVIEW=1` (default set) and `all`:

| view | default set | all views |
|---|---|---|
| episodic | - | 27.0 ms |
| planned | - | 14.0 ms |
| state | 3.8 | 2.2 |
| reader | 2.2 | 1.9 |
| synthesis | 2.0 | 0.6 |
| aggregate | 1.9 | 1.6 |
| ledger | 1.4 | 1.0 |
| span | 1.4 | 1.0 |
| role | 0.9 | 0.8 |
| elapsed | 0.3 | 0.3 |
| consensus | 0.1 | 0.1 |
| **total** | **13.9** | **50.3** |

`episodic + planned` are 82% of the all-views cost, matching the prior
measurement; they are already out of the default set. The remaining default
cost splits roughly into thirds: views, support search, verifier.

## Approaches compared

| # | approach | measurement | outcome |
|---|---|---|---|
| A | trim the view set + lazy gate on an answered base | full-build replay: 19.05 -> 0.93 ms (20x, 28/30 skipped); trace: 13.9 -> 0.67 ms per question; full-500 EM .2638 | **shipped** |
| B | shared-work caches (memo demands, per-turn support features) | replay: 1.10x and 1.09x standalone, 1.27x combined with the trim (i.e. neutral once the pool is small) | **shipped** (safe, small) |
| C | parallel views (4 threads / 8 threads over the same view functions) | replay: 44.2 ms vs 30.6 ms sequential (default set); 143.6 ms vs 127.0 ms (all) | **rejected**: slower, the GIL plus context-cache races eat the overlap |

Also measured and rejected: demand-gated view selection (28-44 ms vs 20 ms -
computing demands per view cost more than the views it skipped) and keeping the
5 extra views (no selected answer, ~14% more organ time).

## Accuracy (full 500, local judge)

| arm | EM | F1 | judge (answerable) | abstain ok | avg taught | peak RSS |
|---|---|---|---|---|---|---|
| base (prior) | .2596 | .3476 | .3553 | 11/30 | 2.806 | 58.1 MB |
| on4 (prior, 9 views) | .2617 | .3511 | .3596 | 10/30 | 2.806 | 58.1 MB |
| on-trim (4 views) | .2617 | .3511 | .3596 | 10/30 | 2.806 | 59.3 MB |
| on-lazy (+ lazy gate) | **.2638** | **.3523** | **.3617** | 10/30 | 2.806 | 59.5 MB |

`on-trim` vs `on4`: 1 gain, 1 loss, p = 1.0. `on-lazy` vs `on-trim`: 2 gains,
1 loss, p = 1.0. Teaching writes are untouched (`avg_taught` 2.806 in every
arm).

## End-to-end 100 cases, 8 workers (paired, `runs/pair100-*.json`)

| arm | wall s | median s | p95 s | sum latency s | EM | median RSS |
|---|---|---|---|---|---|---|
| base run 1 | 45.0 | 2.47 | 5.98 | 310.3 | .2917 | 57.9 MB |
| base run 2 | 45.6 | 2.51 | 5.82 | 311.5 | .2917 | 58.1 MB |
| base run 3 | 64.4 | 4.07 | 8.61 | 446.6 | .2917 | 58.0 MB |
| on run 1 | 53.7 | 2.91 | 8.38 | 359.6 | .2917 | 57.6 MB |
| on run 2 | 40.2 | 2.23 | 5.28 | 278.5 | .2917 | 58.2 MB |
| on run 3 | 47.0 | 2.54 | 6.21 | 322.1 | .2917 | 58.1 MB |
| final lazy, 100 cases | 38.0 | 2.15 | 5.14 | 268.5 | .2917 | 57.8 MB |

Paired per-case ratios against base run 2: on 1.16x, on 0.89x, on 1.01x. The
organ's ~10 ms per case cannot show above this spread. The task's baseline
(111.0 s base / 109.7 s multiview, median 6.00 / 6.26 s) was measured under
heavier host load; the same host today gives 40-64 s for the same code. The
targets 27.8 s / 1.5 s median are not met; the best base run (45.6 s, 2.51 s)
is itself above them.

## Tests

| command | exit | result |
|---|---|---|
| `organ/consumer/multiview_test.py` | 0 | 51 tests OK |
| `organ/consumer/answer_abstain_test.py` | 0 | 0 gate(s) failed |
| `organ/consumer/verifier_test.py` | 0 | OK |
| `tool_system/doc_context_test.py` | 0 | DOC-CONTEXT-OK |
| `tool_system/ingest_folder_test.py` | 0 | 0 failure(s) |
| `tool_system/preference_consumer_test.py` | 0 | 98 passed, 0 failed |
| `tool_system/layering_test.py` | 1 | pre-existing: identical failure on the base worktree (organ/answer_plan.py, fused_context.py, claim_rules.py import core_py) |
| `tool_system/injection_test.py` | 1 | environment: `data root is outside the roots this process serves` |

## Commands (exit codes)

```
cd /data/agent-work/wt-multiview-speed
source research/testing/lme/multiview-speed/env.sh
python3 organ/consumer/multiview_test.py                                     # rc=0
python3 research/testing/lme/multiview-speed/profile_case.py 0               # rc=0
python3 research/testing/lme/multiview-speed/prof_pool.py --workers 8 --sample 24 --out .../prof-8w.json   # rc=0
python3 research/testing/lme/multiview-speed/profile_inproc.py 64            # rc=0
python3 research/testing/lme/multiview-speed/profile_teach.py 0              # rc=0
python3 research/testing/lme/multiview-speed/organ_replay.py --cases 30 --strategies default,lazy_abstain,all  # rc=0
REBAR_MULTIVIEW=1 python3 tool_system/qa_bench.py --workers 8 --judge local \
  --work /data/agent-work/tmp/mv-speed-full-on \
  --out research/testing/lme/multiview-speed/runs/full-on-trim.json          # rc=0
REBAR_MULTIVIEW=1 python3 tool_system/qa_bench.py --workers 8 --judge local \
  --work /data/agent-work/tmp/mv-speed-full-lazy \
  --out research/testing/lme/multiview-speed/runs/full-on-lazy.json          # rc=0
python3 tool_system/qa_bench.py --workers 8 --sample 100 --work ... --out .../pair100-*.json  # rc=0 (x6)
REBAR_MULTIVIEW=1 REBAR_MULTIVIEW_TRACE=/data/agent-work/tmp/mv-final-trace.jsonl \
  python3 tool_system/qa_bench.py --workers 8 --sample 100 --out .../final100.json             # rc=0
python3 research/testing/lme/multiview-improve/paired.py runs/full-on-lazy.json runs/full-on-trim.json  # rc=0
python3 research/testing/lme/multiview-speed/summarize.py <arm>=<report.json> ... --base base2         # rc=0
```

## Residual

- The 4x end-to-end target is not reachable from the multi-view organ: it is
  1-3% of the path. Reaching 27.8 s needs the shared per-case cost (server
  start per session date, teaching turns through the full docs answer path,
  docs ingest claim extraction, worker spawn/imports), which is outside this
  branch's scope.
- Host load moves a 100-case run by 1.6x with identical code; every paired
  claim above is within-run, and the absolute numbers are not comparable
  across hours.
- The lazy gate is a policy change for `REBAR_MULTIVIEW=1` only; `all` and
  explicit lists are unchanged. Its accuracy evidence is the full-500 pair
  (+2/-1, p = 1.0), which is within noise but not a proof of equality.
- `parallel4` timed the futures from `result()`, so its per-view numbers are
  not per-view; its total is the comparison that matters.
