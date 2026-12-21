# Multi-view answer generator: reliability, latency and default-worthiness

Branch `lme/multiview-improve`, worktree `/data/agent-work/wt-improve-multiview`,
based on `c0308ffb` (master, which already merged `lme/multiview-generator`).
CPU-only; no model server; `TMPDIR=/data/agent-work/tmp`. Dataset
`/data/longmemeval/data/longmemeval_oracle.json` (500 cases: 470 answerable,
30 `_abs`). Harness `tool_system/qa_bench.py --judge local` (the local judge is
a labelled approximation of the official GPT-4 judge). The requested resume
path `/data/agent-work/wt-test-super-gap-lme-multiview` does not exist on this
host; the work continued in the worktree above.

No answer lookup, no training, no scorer edits.

## Verdict

**Not default-worthy.** The best measured arm is +0.0064 EM (4 gains, 1 loss),
95% paired bootstrap CI [-0.002, +0.016], exact McNemar p = 0.375. The final
guarded arm is +0.0021 EM, CI [-0.004, +0.008], p = 1.0. Heldout is -0.0118 EM
(one case). The manufactured pool's gold recall is 25.8%, barely above the
reader's own 24.2% accuracy, so even an oracle selector over this pool could
gain only 7 cases (+1.7 EM points) in the final arm (9 in v1). Keep the organ opt-in.

The one consistent positive is `single-session-assistant`: EM .2679 -> .3036,
F1 .3376 -> .3733, judge .2857 -> .3214. `multi-session` loses one case; every
other type is unchanged.

## Arms

| arm | what it is | EM | F1 | overall acc | judge (answerable) |
|---|---|---|---|---|---|
| base | `REBAR_MULTIVIEW` unset | .2596 | .3476 | .2660 | .3553 |
| v1 | merged organ, all 11 views | **.2660** | **.3548** | **.2700** | **.3638** |
| v2 | v1 + planned/consensus as overriders | .2362 | .3268 | .2420 | .3319 |
| v3 | v2 minus those overriders, safer gates | .2617 | .3505 | .2660 | .3596 |
| v4 | final: default view set, teach skip, cache, corroboration gates | .2617 | .3511 | .2660 | .3596 |

Paired against base on the same 500 cases (EM over all rows; the abstention rows
score 0 in both arms, so the delta equals the headline delta):

| arm | delta EM | 95% CI | gain/loss | McNemar p | delta judge | CI | p |
|---|---|---|---|---|---|---|---|
| v1 | +.0060 | [-.002, +.016] | 4/1 | .375 | +.0080 | [-.002, +.018] | .219 |
| v4 | +.0020 | [-.004, +.008] | 2/1 | 1.000 | +.0040 | [-.004, +.012] | .625 |

v2 was rejected by measurement: allowing the `planned` view to override picked
it 62 times for 13 gains and 13 losses (and `consensus` 4 times, 0 correct).

## Generalization and heldout

| arm | EM | F1 | judge | paired delta EM | CI | p |
|---|---|---|---|---|---|---|
| heldout-85 base | .2235 | .3440 | .3765 | | | |
| heldout-85 v4 | .2118 | .3381 | .3647 | -.0118 | [-.0353, 0] | 1.0 |
| masked-100 base | .0000 | .0000 | - | | | |
| masked-100 v4 | .0000 | .0000 | - | 0 | 0 | 1.0 |
| shuffled-100 base | .2800 | .3768 | .4700 | | | |
| shuffled-100 v4 | .2800 | .3768 | .4700 | 0 | 0 | 1.0 |

Masked is the anti-leak probe: `leak_correct` is 0 in both arms, so the organ
manufactures nothing from removed evidence. It changes no answer at all on
shuffled.

## Per-type EM / F1 (full-500, v4 vs base)

| type | n | base EM/F1 | v4 EM/F1 | judge base -> v4 |
|---|---|---|---|---|
| knowledge-update | 78 | .4861/.5484 | .4861/.5484 | .5278 -> .5278 |
| multi-session | 133 | .1240/.1550 | .1157/.1475 | .1240 -> .1240 |
| single-session-assistant | 56 | .2679/.3376 | .3036/.3733 | .2857 -> .3214 |
| single-session-preference | 30 | .0000/.1836 | .0000/.1836 | 1.0 -> 1.0 |
| single-session-user | 70 | .5156/.5942 | .5156/.5942 | .5781 -> .5781 |
| temporal-reasoning | 133 | .1890/.3362 | .1890/.3407 | .2441 -> .2441 |

## Per-view attribution (v4 trace, 454 graded questions joined)

Pool gold recall 25.8% (117). Base correct 110. Selection headroom = 7 cases.

| view | candidates | gold in pool | selected | correct | gain | loss |
|---|---|---|---|---|---|---|
| reader | 291 | 94 | 0 | 0 | 0 | 0 |
| ledger | 211 | 6 | 0 | 0 | 0 | 0 |
| state | 74 | 8 | 7 | 1 | 1 | 1 |
| synthesis | 11 | 2 | 10 | 1 | 0 | 0 |
| aggregate | 35 | 6 | 6 | 2 | 0 | 1 |
| elapsed | 38 | 1 | 2 | 0 | 0 | 0 |
| role | 94 | 0 | 0 | 0 | 0 | 0 |
| consensus | 4 | 0 | 0 | 0 | 0 | 0 |

`reader` carries almost all of the pool's recall. `ledger`, `role`, `consensus`
and (under `all`) `episodic` never supply a selected answer. Coverage:
421/501 traced questions have at least one candidate, 1.64 candidates per
question, 25 challenger selections (5%). Answerable base abstentions: 93, of
which 45 are filled. `_abs` refusals kept: 9/28 by the organ arm vs 11/30 for
the base consumer, i.e. multiview costs one refusal.

## Why the ceiling is low

Of the 348 base-wrong answerable cases, the gold answer appears verbatim in
the archive for 91 and all of its numbers appear for 119, so the information is
present. But it is inside a single sentence for only 19, and the sentence with
the best question-term overlap contains it for 5. A naive quote extractor would
therefore recover 1-2% of the wrong cases. `multi-session` has the most
verbatim headroom (48 of 106 wrong), which is exactly where a count over
mentions is not an event count and `aggregate` was measured to be harmful when
trusted alone (.2319 EM).

Surface normalization is not the gap either: number-word canonicalization
would turn 5 of the 348 wrong answers into exact matches, article/punctuation
stripping 0. Preference questions are structurally EM 0 (the gold is a meta
sentence such as "The user would prefer ...", which the judge credits the
consumer's prose answer for), so they cannot contribute EM.

Single-run churn is +/-1 case, which is the same size as every observed gain;
that is why no arm clears the CI.

## Latency and memory

Prior claim: ~4x. Measured on this commit/harness: **not reproduced**.

- Back-to-back 100-case pair, 8 workers: base 111.0 s, multiview 109.7 s.
- Per case: median 6.00 s -> 6.26 s, mean 7.37 s -> 7.47 s (+1.3%), p95
  16.1 s -> 14.5 s. Median peak RSS 58.1 MB in both arms.
- In-process organ time (from the trace): 23.2 ms per call with the default
  view set, 126.3 ms with all views (`episodic` 58.6 ms + `planned` 44.3 ms
  are 82% of it).
- The answer path is I/O-bound on MCP round trips (median case 5-6 s), so the
  organ's CPU hides in idle time with 8 workers. It is not free under CPU
  saturation, but it does not move end-to-end wall time here.

Teaching writes went through the same consumer: on the v1 trace 1430 of 1926
answer-path records were "remember that ..." / confirmation utterances. The
final code skips the organ for them (`is_teaching`), which leaves `avg_taught`
at 2.806 in every arm - the writes are unchanged - and removes three quarters
of the organ's calls.

## Determinism

40 cases, `--repeat 2`, final code: `stable=True`, 0 field flips (status,
reason, tool, pred, em, f1, ok, correct, contains_gold, invented_numbers), 0
metric spread. A unit test also asserts two `build_pool` runs on the same
context produce identical traces (wall time excluded).

## Code changes (branch)

`organ/consumer/multiview.py`
- `is_teaching()` guard: teaching/confirmation utterances never run the views.
- `_aggregate_once()`: one aggregate per question, shared by `aggregate` and
  `consensus`.
- `Candidate.views`: dedupe unions the agreeing views, and the score rewards
  corroboration.
- `select()`: verifier rejections need corroboration or a checked computation;
  overrides must match the demanded type; `state`/`elapsed` fills need a verdict
  or corroboration; the `planned`/`consensus` override experiment is reverted
  with the measurement in a comment.
- Confidence is recalibrated from the verifier verdict and agreement instead of
  staying each view's constant.
- Trace records `views`, per-view `timing_ms` and `total_ms`.
- `settings()`: `1`/`on` runs `DEFAULT_VIEWS` (measured set), `all` runs every
  view, comma lists unchanged.

`docs/reference/env.md` documents the `1`/`all` grammar and the teaching skip.
`organ/consumer/multiview_test.py`: 39 -> 51 tests.

Test status: `multiview_test.py` 51 OK; `answer_abstain_test.py`,
`verifier_test.py`, `doc_context_test.py`, `ingest_folder_test.py`,
`preference_consumer_test.py` pass. `layering_test.py` fails identically on
master (pre-existing: organ/answer_plan.py, fused_context.py, claim_rules.py
import core_py). `injection_test.py` fails on this host with "data root is
outside the roots this process serves" (environment, not this change).

## Commands (all exit codes)

```
cd /data/agent-work/wt-improve-multiview
source research/testing/lme/multiview-improve/env.sh
python3 organ/consumer/multiview_test.py                                  # rc=0, 51 tests
python3 tool_system/qa_bench.py --workers 8 --judge local \
  --work /data/agent-work/tmp/mv-full-base --out research/testing/lme/multiview-improve/runs/full-base.json      # rc=0
REBAR_MULTIVIEW=1 REBAR_MULTIVIEW_TRACE=/data/agent-work/tmp/mv-full-on.trace.jsonl \
  python3 tool_system/qa_bench.py --workers 8 --judge local \
  --work /data/agent-work/tmp/mv-full-on --out research/testing/lme/multiview-improve/runs/full-on.json        # rc=0
REBAR_MULTIVIEW=1 REBAR_MULTIVIEW_TRACE=/data/agent-work/tmp/mv-full-on4.trace.jsonl \
  python3 tool_system/qa_bench.py --workers 8 --judge local \
  --work /data/agent-work/tmp/mv-full-on4 --out research/testing/lme/multiview-improve/runs/full-on4.json      # rc=0
bash research/testing/lme/multiview-improve/run_variants.sh on4                                              # rc=0
python3 research/testing/lme/multiview-improve/paired.py runs/full-on4.json runs/full-base.json              # rc=0
python3 research/testing/lme/multiview-improve/analyze.py runs/full-on4.json /data/agent-work/tmp/mv-full-on4.trace.jsonl
```

Artifacts: `runs/*.json` (qa_bench reports), `runs/*.log`, `analyze.py`,
`paired.py`, `replay.py`, `run_variants.sh`, `env.sh` in this directory.
Traces stay under `/data/agent-work/tmp/` because they are diagnostic scratch.

## Residual

- No new view was added; the measured supply gap (pool recall = reader recall)
  would need event-identity aggregation or a real span generator, not a gate.
- The selection headroom (7-9 cases) bounds every ranking change I can make on
  this pool; three gate families were measured and none cleared noise.
- Latency is host-load sensitive; the paired 100-case pair is the trustworthy
  number, the per-run medians across hours are not comparable.
