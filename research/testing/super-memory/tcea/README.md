# TCEA on real LongMemEval rows - test report

Candidate: **TCEA - three-clock evidence algebra** (super-memory finding 3.1:
`research/findings/2026-12/super-memory/README.md`).
Base: `rebar` master `d9e0da0b` (`research/tcea-test` worktree
`/data/agent-work/wt-test-supermem-tcea`).
Dataset: `/data/longmemeval/data/longmemeval_oracle.json` (500 cases, sha256
`cd8beca15b60b31f4fe823f7b637b38a040d8d4f066e163e3f8b7f915dfd953b`), the
oracle slice.

## Verdict

**Not supported on this benchmark, through the engine path tested.**  The
clock metadata TCEA asks for already exists in the state layer (event and
mention clocks), and the two clocks it adds - an explicit consumer cutoff and
an ingest tie-break - change internal state selections but **no final answer**
on a 120-case paired sample: EM, F1 and the local judge are identical in the
off / clocks / full configurations.  Aspect changes no answer either.

The reason is structural, not a weak implementation:

| TCEA precondition | Measured on the oracle slice |
|---|---|
| ingest time differs from event time | **0 / 500** cases (haystack order is date order) |
| a session after the consumer time | **0 / 500** cases |
| event time after consumer time | non-decisive: the consumer cutoff dropped mentions in 62 / 142 traced calls, with no answer change |
| session-selection errors dominate | **at least 16 / 470** answerable rows cite a non-gold session |

So `supersede@ingest` has nothing to decide (the clocks coincide) and
`admit@consumer` decides but never changes the rendered answer, and the
remaining clock-shaped errors are a small share of the gap.  The benchmark's own protocol (oracle slice = evidence sessions only,
chronological, asked after the last session) removes exactly the conditions
TCEA is designed for.  The findings' predicted "+3 to +6 overall EM" is not
observed; the measured delta is 0.

## Headline before/after

| set | n | EM before | EM after | F1 before | F1 after | local judge before | local judge after | prediction changes |
|---|---|---|---|---|---|---|---|---|
| full-500 | 500 | .2617 | .2617 | .3487 | .3487 | 168/470 = .3574 | 168/470 = .3574 | **0 / 500** |
| heldout (20%) | 85 | .2289 | .2289 | .3523 | .3523 | 32/83 = .3855 | 32/83 = .3855 | **0 / 85** |
| paired sample (off / clocks / full) | 120 | .2920 | .2920 | .3979 | .3979 | 55/113 = .4867 | 55/113 = .4867 | **0 / 120** (each config) |

The TCEA configurations are separate runs over the same cases, so the
"after" columns are measured, not inferred: 885 paired case comparisons
(500 full + 85 heldout + 120 off-vs-clocks + 120 off-vs-full + 60 shuffled),
zero changed predictions, zero EM/F1/judge change.

## What was built

Engine worktree branch `research/tcea-test` (never master):

1. `organ/consumer/tcea.py` - the algebra prototype: a record carrying
   `event_interval`, `ingest_time`, `consumer_time`, `aspect`, source,
   authority, principal and payload; the aspect classifier
   (standing/ongoing/completed); interval arithmetic (duration of an open
   interval, union without double counting, distinct change points); the
   operator-to-clock table (`aggregate@event`, `supersede@ingest`,
   `admit@consumer`, `render@consumer`); and the three operators.
2. `organ/consumer/state_keys.py` - the existing append-only state index
   (event time + mention time + validity intervals) now consumes the algebra
   behind `REBAR_TCEA`:
   - mentions carry `aspect`, `ingest_time` (archive arrival order as a
     monotone sequence clock) and `consumer_time`;
   - `resolve` uses the consumer clock as the admission cutoff when the
     question names no "as of" date, and aspect only as an event-time
     tie-break (a newer statement still wins even when phrased as a
     completed change);
   - `rank_package` reads the consumer clock from `REBAR_BASE_DATE` (the
     question date the harness pins) and records the clock each operator
     read in `verification.state` and in the coverage trace.
3. `organ/consumer/tcea_test.py` - 22 algebra checks (all pass).

`REBAR_TCEA` is a measurement switch, not a product default:

| value | behaviour |
|---|---|
| `0`/unset (default) | byte-identical to master; the 19 existing state-key tests pass |
| `clocks` | event + ingest + consumer clocks, aspect recorded but not used in selection (ablation) |
| `1` | full algebra |

## Clock/aspect annotation of the 500 rows

`annotate.py` tags every question with the clock its answer governs
(consumer/event/ingest/single), whether aspect can matter, and the sessions
that actually carry the gold answer, then joins a saved report against the
tags.  It reads the dataset and a saved report only - never the engine, and
nothing it computes is fed back into a run.

Question tags (500 cases):

| tag | n |
|---|---|
| event clock | 286 |
| consumer clock | 96 |
| ingest clock | 40 |
| single-session (no selection) | 78 |
| aspect can matter | 226 |
| relative-date question (consumer clock) | 115 |
| tied session dates (event-clock ties) | 118 |
| multi-session cases | 324 |

Baseline (current main, reproduced: full-500 EM .2617 / F1 .3487 / local judge
.3574), joined against the tags:

| clock | n | EM | F1 | local judge | gold-session hit | stale-for-current | consumer violation | aspect mismatch |
|---|---|---|---|---|---|---|---|---|
| consumer | 96 | .3854 | .4375 | .4479 | .86 | 11 | 0 | .5714 |
| event | 286 | .1713 | .2618 | .2238 | .8475 | 0 | 0 | .0789 |
| ingest | 40 | .2500 | .2915 | .25 | 1.0 | 0 | 0 | 0 |
| single | 78 | .3462 | .4534 | .6538 | 1.0 | 0 | 0 | 0 |

Error classes (470 answerable rows, plus 30 abstentions):

| class | n | EM |
|---|---|---|
| no session citation | 238 | .2311 |
| right session, wrong value | 72 | 0 |
| gold session not locatable | 77 | 0 |
| wrong session | 16 | .0625 |
| right session | 67 | 1.0 |

The union of clock-shaped error classes (wrong session, stale-for-current,
aspect mismatch) covers at most **28 / 470 answerable rows = 6.0%**, even if
every one were repaired perfectly.  That is the ceiling for any metadata-only
clock repair on this benchmark.

The clock-shaped repair target is the **stale-for-current** set: 11
knowledge-update rows cite a session older than the latest one, and for 4 of
them the latest session does carry the gold answer (TCEA-repair headroom,
all currently EM 0).  That ceiling is 4/470 answerable rows ~ .0085 EM even
if every one were repaired perfectly.

Aspect: the latest evidence session of a knowledge-update case is classified
`completed` in 61/78 cases (the update is phrased as a finished change, "I
switched to...", "I sold...").  A naive "completed is not current" aspect rule
would therefore *break* knowledge update.  Aspect is only safe as a
tie-break, which is how it is wired.

## Paired engine runs (120-case sample)

The sample is `qa_bench --sample 120 --seed 0`, type-balanced 20 per type -
the same 120 cases as the independent-judge sample.

| configuration | EM | F1 | local judge (answerable) | prediction diffs vs off |
|---|---|---|---|---|
| TCEA off | .2920 | .3979 | 55/113 = .4867 | - |
| TCEA clocks | .2920 | .3979 | 55/113 = .4867 | 0 |
| TCEA full | .2920 | .3979 | 55/113 = .4867 | 0 |

Per type, all three configurations are identical:

| type | n | EM | F1 | local judge |
|---|---|---|---|---|
| knowledge-update | 20 | .5294 | .5529 | 9/17 |
| multi-session | 20 | .1579 | .1930 | 3/19 |
| single-session-assistant | 20 | .4000 | .5588 | 9/20 |
| single-session-preference | 20 | 0 | .1782 | 20/20 |
| single-session-user | 20 | .5294 | .6353 | 9/17 |
| temporal-reasoning | 20 | .2000 | .3179 | 5/20 |

(EM/F1 per type are over the 20 rows; the judge denominator excludes
abstentions, so it is 17-19 rows.)

The state layer did fire: 82 distinct questions in the sample reached
`rank_package` per configuration; under the full algebra the consumer clock
dropped at least one mention (admitted < chain) in 62 of 142 traced calls,
while the aspect field classified the selected mention as standing 103,
ongoing 30, completed 5, unknown 4.  None of those decisions changed the
rendered answer.  At full scale (710 state-layer calls over 374 distinct
questions) the same holds: the consumer clock dropped a mention in 313 calls,
the selected mention was standing 509 / ongoing 141 / completed 51 / unknown 9,
and EM, F1 and the judge are bit-identical to the baseline.

Independent judge: the 120-case sample is the same sample the independent
judge scored on Dec 19 (44/113 answerable = .3894).  TCEA changes none of the
120 responses, so the independent-judge delta is **0 by construction** - a
judge cannot change a label for a response it never sees change.  The
absolute number is not a current-main measurement (26 of the 120 responses
changed between the judged commit `b3f1463c` and current main), which is why
the local proxy is used for the absolute after numbers and the independent
labels only for the delta.

## Generalization probes

| probe | config | n | EM | F1 | local judge | prediction diffs vs off |
|---|---|---|---|---|---|---|
| heldout 20% | off | 85 | .2289 | .3523 | 32/83 = .3855 | - |
| heldout 20% | full | 85 | .2289 | .3523 | 32/83 = .3855 | **0 / 85** |
| shuffled (sample 60) | off | 60 | .2759 | .3969 | 28/58 = .4828 | - |
| shuffled (sample 60) | full | 60 | .2759 | .3969 | 28/58 = .4828 | **0 / 60** |
| masked (sample 60) | full | 60 | .0000 | .0000 | 0/58 | leakage probe: nothing survives evidence removal |

The shuffled probe is the closest real-data stand-in for TCEA's own premise
(arrival order no longer equals event order), and it also changes nothing:
the state layer's clocks are not what the reader uses.  The masked probe
shows no leakage - TCEA adds no evidence and answers nothing when the
evidence is removed.


## Simulation prediction vs measured

The finding's clock simulation (`sim_memory.py`, section B) reports:
flat reader .34-.46, no-aspect .68-.70, full clock .87-.91.  That simulation
gives each reader a *record store* and asks it to compute current value,
duration, distinct count and value-before-time directly; the clock fields are
the only difference between the three readers.

The Rebar path is not that shape.  The archive returns the same retrieved
sessions to the same reader in all three configurations, and the state layer's
clock fields only reorder or drop evidence inside a package that already
contains the answer session in ~85% of locatable rows.  Hence the measured
delta is 0 even though the internal decisions differ (62/142 traced calls had
a consumer-clock drop, and aspect could only break event-time ties).  The simulation's ordering
is not contradicted by this test; it is untested, because the benchmark does
not expose a reader that consumes the record fields directly.

## Leakage

- The TCEA code reads no benchmark, gold answer, question id or judge label.
  It reads the archive text, archive dates, arrival order and
  `REBAR_BASE_DATE`.
- The annotation reads the gold answer and `answer_session_ids` but is an
  offline join; its output is never an engine input.
- Before/after runs use the same dataset file and the same harness flags; the
  only difference is `REBAR_TCEA`.
- The 120-case independent-judge labels are reused as a *scoring* reference
  only, and the reuse is qualified: 26 of the 120 responses changed between
  the Dec-19 judged run (`b3f1463c`) and current main, so those labels are
  stale for current rows.  Since TCEA changes no prediction, the TCEA delta
  is still 0, but the absolute independent-judge number is not a
  current-main measurement.
- The masked generalization probe (below) is the anti-benchmaxxing check: a
  TCEA answer that survives removal of the evidence would be leakage.

## Residual

1. **Oracle slice.** The oracle haystack is only evidence sessions (mean 1.9),
   so session retrieval is trivially correct and TCEA's selection operators
   have little to select.  A full `longmemeval_s` haystack with distractors
   would test retrieval-clock behaviour; it was not run.
2. **Chronological, past-only data.** Ingest order equals event order in all
   500 cases and no session is after the question date, so two of TCEA's three
   clocks coincide with the third by construction.  Out-of-order arrival and
   future-dated evidence - the cases the algebra exists for - are absent.
3. **One integration surface.** TCEA is wired into the state layer
   (`state_keys`), which is the engine's existing clock-typed read.  The
   episodic duration/count path (`episodic_ledger._led_interval`) was not
   rewired; that is where the simulation predicts aspect's 18-22 points, and
   it remains untested here.
4. **Aspect classifier is a surface heuristic** over English cue words; it is
   not a trained classifier, and the ablation (`clocks`) measures what it is
   worth rather than assuming it.
5. **Judges.** The local proxy is an approximation of the official GPT-4o
   judge and is visibly wrong on preferences (20/20 yes with EM 0).  The
   independent judge is the session model on 120 cases, not the official
   judge, and is stale for the 26 changed rows.
6. **Sample noise.** A repeated baseline flipped one prediction in the
   harness's own determinism check (EM flip 0, F1 spread .0009), so only
   differences larger than that are meaningful; the TCEA difference is zero
   in all three configurations, not merely small.
7. **Annotation heuristics.** Gold-session location is exact/fuzzy string
    matching (283/500 cases locatable); citation parsing is from the saved
    source strings, and 238 answerable rows carry no session citation at all.

## Commands and exit codes

All runs in `/data/agent-work/wt-test-supermem-tcea` unless noted.  Rust
artifacts are the main checkout's CPU builds (read-only use; this worktree
builds nothing):

```
REBAR_FASTPATH_LIB=/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so
REBAR_ORGAN_RS_BIN=/home/eclipse/Documents/GitHub/rebar/organ-rs/target/release/rebar-organ
TMPDIR=/data/agent-work/tmp
```

| # | Command | Exit |
|---|---|---|
| 1 | `git worktree add -b research/tcea-test /data/agent-work/wt-test-supermem-tcea master` | 0 |
| 2 | `python3 organ/consumer/tcea_test.py` | 0 (22 checks) |
| 3 | `python3 organ/consumer/state_keys_test.py` | 0 (19 tests) |
| 4 | `python3 organ/consumer/multiview_test.py` | 0 |
| 5 | `python3 tool_system/qa_bench.py --workers 4 --judge local --work /data/agent-work/tcea-work/baseline --out /data/agent-work/tcea-work/baseline.json` | 0 |
| 6 | `python3 tool_system/qa_bench.py --sample 120 --workers 4 --judge local` with `REBAR_TCEA=0` | 0 |
| 7 | same with `REBAR_TCEA=clocks` | 0 |
| 8 | same with `REBAR_TCEA=1` | 0 |
| 9 | `python3 research/testing/super-memory/tcea/annotate.py --rows /data/agent-work/tcea-work/baseline.json --out ... --md ...` | 0 |

| 10 | full-500 with `REBAR_TCEA=1` (`--workers 4 --judge local`) | 0 |
| 11 | heldout 85 with `REBAR_TCEA=0` / `REBAR_TCEA=1` (`--workers 2 --judge local`) | 0 / 0 |
| 12 | shuffled sample 60 with `REBAR_TCEA=0` / `REBAR_TCEA=1` | 0 / 0 |
| 13 | masked sample 60 with `REBAR_TCEA=1` | 0 |
| 14 | `python3 research/testing/super-memory/tcea/collect.py --root /data/agent-work/tcea-work --out research/testing/super-memory/tcea` | 0 |

## Reproduction

```bash
# worktree (from the rebar checkout)
git worktree add -b research/tcea-test /data/agent-work/wt-test-supermem-tcea master
cd /data/agent-work/wt-test-supermem-tcea

# algebra tests
python3 organ/consumer/tcea_test.py
python3 organ/consumer/state_keys_test.py

# paired LME sample (Rust env above)
for T in 0 clocks 1; do
  REBAR_TCEA=$T REBAR_COVERAGE_TRACE=/data/agent-work/tcea-work/trace_$T.jsonl \
    python3 tool_system/qa_bench.py --sample 120 --workers 4 --judge local \
      --work /data/agent-work/tcea-work/tcea_$T --out /data/agent-work/tcea-work/tcea_$T.json
done

# annotation join against a saved report
python3 research/testing/super-memory/tcea/annotate.py \
  --rows /data/agent-work/tcea-work/baseline.json \
  --out research/testing/super-memory/tcea/annotation_baseline.json \
  --md research/testing/super-memory/tcea/annotation_baseline.md
```
