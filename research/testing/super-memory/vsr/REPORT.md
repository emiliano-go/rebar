# VSR test - version-scoped retrieval on LongMemEval

Date 2026-12-20. This is a measurement report for the VSR candidate in
[the super-memory findings](../../../findings/2026-12/super-memory/README.md#37-vsr---version-scoped-retrieval-for-historical-queries),
not a plan.

Repo `/home/eclipse/Documents/GitHub/rebar` at `e5449782` (master).
Worktree `/data/agent-work/wt-test-supermem-vsr`, branch
`research/supermem-vsr`. No push, no main-branch edit, no server restart.

Dataset `/data/longmemeval/data/longmemeval_oracle.json`, harness digest
`cd8beca15b60b31f4fe823f7b637b38a040d8d4f066e163e3f8b7f915dfd953b`
(the same digest as the saved reference report). CPU only; no GPU, no model
server, no API judge. The local proxy judge `local-conservative-v1` is used
and is labelled an approximation everywhere.

## What was implemented

VSR's mechanism from the candidate note: a version log with event and
ingest times, a snapshot at the question's target time, query-time version
selection, and a leakage audit that later versions must not enter.

- [vsr.py](../../../../organ/consumer/vsr.py): question scope
  (`initial`/`previous`/`as_of`/`current`/`none`/`span`/`ambiguous`), time
  target resolution (explicit dates, month-year, "N weeks ago", "last
  month", weekday, as-of phrases), version cutoff, snapshot filtering, and
  an opt-in JSONL audit (`REBAR_VSR_AUDIT`).
- [state_keys.py](../../../../organ/consumer/state_keys.py): span
  questions are no longer treated as state reads; the as-of target is
  resolved from the question; for historical scopes every evidence row from
  a session after the selected version is dropped from the context package
  (not just chain rows with identical offsets); the resolution is written to
  `verification.state` and the audit; `initial` ties prefer a value-bearing
  mention.
- [multiview.py](../../../../organ/consumer/multiview.py): the state view
  resolves an as-of question against the parsed target date.
- [longmemeval_run.py](../../../../tool_system/longmemeval_run.py) and
  [qa_bench.py](../../../../tool_system/qa_bench.py): a paired `snapshot`
  variant that keeps only the sessions in the VSR scope (for a current or
  unscoped question, all but the latest distinct session date, so the pair
  measures whether the latest version changed the answer in either
  direction).
- [vsr_audit.py](../../../../tool_system/vsr_audit.py): offline leakage
  audit over saved rows. It classifies the scope, builds the prefix/later
  text, and counts `later_only` (historical question answered from a later
  version), `prefix_only` (current question answered from an older
  version), and evidence dates after the cutoff.
- Tests: [vsr_test.py](../../../../organ/consumer/vsr_test.py) (13 gates)
  plus the existing state-key, multiview, state-resolve and qa-bench suites.

## Commands and exit codes

| # | Command (abridged) | Exit |
|---|---|---|
| 1 | `git worktree add -b research/supermem-vsr /data/agent-work/wt-test-supermem-vsr master` | 0 |
| 2 | `qa_bench.py <211 KU+temporal qids> --workers 8 --variant baseline --variant masked --variant shuffled --judge local` (before) | 0 |
| 3 | `pytest organ/consumer/vsr_test.py organ/consumer/state_keys_test.py` | 0 (32 passed) |
| 4 | `pytest organ/consumer/multiview_test.py organ/consumer/state_resolve_test.py tool_system/qa_bench_test.py` | 0 (44 passed) |
| 5 | `qa_bench.py <same 211 qids> --workers 8 --variant baseline --variant masked --variant shuffled --variant snapshot --judge local` (after) | 0 |
| 6 | `qa_bench.py --workers 8 --judge local` (full 500, after) | 0 |
| 7 | `vsr_audit.py <report> --compare <earlier report>` | 0 |

One after-run was killed and discarded because `vsr.py` changed while it was
running; it produced no result file. The runs above all used the frozen code
at the committed revision.

The Rust artifacts were the main checkout's CPU builds (the worktree does
not build Rust):
`librebar_core.so` sha256 `3353f140a169...`, `rebar-organ` sha256
`71f26c01c386...`.

## Results

### Full 500 (the reference numbers in the brief)

Before is the saved row set [full_500_before_reference.json](full_500_before_reference.json)
(copied from `/data/agent-work/lme-semantic-results/sem-final.json`; same
dataset digest, exactly the brief's .2617/.3497/.3574). After is
[after_full_500_local.json](after_full_500_local.json).

| Metric | Before | After VSR | Delta |
|---|---|---|---|
| EM (470 answerable) | 0.2617 | 0.2617 | +0.0000 |
| F1 | 0.3497 | 0.3491 | -0.0006 |
| Local judge accuracy | 0.3574 (168/470) | 0.3574 (168/470) | +0.0000 |
| Answered | 384 | 385 | +1 |
| Abstention correct | 11/30 | 11/30 | 0 |

Per type, every EM and judge number is unchanged; only temporal-reasoning
F1 moves: 0.3362 -> 0.3339 (-0.0022). The one extra answered row
(`b6019101`) is not correct. Full comparison:
[comparison_full_500.json](comparison_full_500.json).

### Subset: 211 knowledge-update + temporal-reasoning rows

Baseline rows only; 199 answerable. Before
[before_subset_baseline_masked_shuffled.json](before_subset_baseline_masked_shuffled.json),
after
[after_subset_baseline_masked_shuffled_snapshot.json](after_subset_baseline_masked_shuffled_snapshot.json).

| Metric | Before | After VSR | Delta |
|---|---|---|---|
| EM | 0.2965 | 0.2965 | +0.0000 |
| F1 | 0.4129 | 0.4115 | -0.0014 |
| Local judge accuracy | 0.3467 (69/199) | 0.3467 (69/199) | +0.0000 |
| knowledge-update EM | 0.4861 | 0.4861 | 0 |
| temporal-reasoning EM | 0.1890 | 0.1890 | 0 |

Heldout split (37 rows, all answerable, `heldout()` hash split): identical
before and after, EM 0.2432, F1 0.4307, judge 11/37.

Generalization probes (paired on the base qid):

| Probe | Before EM | After EM | Note |
|---|---|---|---|
| masked | 0.0000 (0/6 leak-correct) | 0.0000 (0/6) | evidence removal leaves no correct answer |
| shuffled | 0.2965 | 0.2965 | session order is invariant |
| snapshot | n/a | 0.2965 (F1 0.4069, -0.0047) | 8 rows actually drop a session: 1 fixed, 1 broke |

The 8 effective snapshot rows: `10e09553` fixed (baseline `2` EM 0 ->
snapshot `7` EM 1), `e66b632c` broke (baseline `27 minutes and 45 seconds`
EM 1 -> snapshot `June 24th` EM 0); the other six stay wrong in both.
Baseline-only comparison: [comparison_subset_baseline.json](comparison_subset_baseline.json).

### How often VSR has a version to select

Scope of the 500 oracle questions (same in before/after; scope is read from
the question, not the answer):

| Scope | Rows |
|---|---|
| none | 253 |
| span / computation | 150 |
| previous | 56 (only 11 have a multi-date memory) |
| current | 30 |
| initial | 5 |
| ambiguous (past and current in one question) | 6 |

219 rows have at least two distinct session dates. Only **11 rows (2.2%)**
are historical questions over such a memory, i.e. the rows where VSR's
snapshot policy actually applies. The remaining "previous"/"initial"
questions are mostly single-session wording ("before I bought X") with no
version to select.

### Leakage audit

[audit_full_before.json](audit_full_before.json) and
[audit_full_after.json](audit_full_after.json), over the same saved rows:

| Group (multi-date memory) | Before | After |
|---|---|---|
| Historical rows, n | 11 | 11 |
| later-only answer (later-version leakage) | 0 | 0 |
| prefix-only answer | 2 | 2 |
| answer evidence after the cutoff | 2 | 1 |
| EM | 0.0909 | 0.0909 |
| Current/unscoped rows, n | 208 | 208 |
| prefix-only answer (stale) | 16 | 16 |
| later-only answer (latest used) | 33 | 34 |

The engine-side audit ([engine_audit_full_after.json](engine_audit_full_after.json);
737 `rank_package` events in the full-500 after run) shows the scope firing: 29 events got a cutoff and 235 evidence rows were
dropped from later versions (23 `previous` events, 6 `initial`). Most of those
events are the harness's own "remember that ..." teaching turns; among real
questions the drops are `07741c44`, `50635ada`, `e66b632c`, `10e09553`,
`9bbe84a2`, `89941a94` and the two "how many plants did I initially plant"
rows (about 10 rows each).

## Reading

1. **VSR is metric-neutral on LongMemEval.** EM and judge accuracy are
   exactly unchanged on the full 500 and on the 211-row subset; F1 moves by
   -0.0006 (full) and -0.0014 (subset). There is no accuracy case for it.
2. **The candidate's own negative prediction is what happened.** The brief's
   falsifier says the gain is small if temporal questions are mostly "when
   did X" rather than "what was X before Y". 150 rows are span/ordering
   computations and 253 have no version cue; only 11 historical rows have a
   versioned memory. Version scope is too rare on this benchmark to move the
   headline.
3. **Leakage was already near zero at the answer level.** No historical row
   before the change answered from a later version (`later_only` 0/11). The
   measurable leakage was evidence-level: 2 historical rows carried
   post-cutoff evidence before, 1 after. The VSR filter did what it claims
   (`07741c44`: 9 later-version rows dropped), but the answer was wrong
   anyway.
4. **Correct version selection is not correct answer extraction.** For
   `07741c44` the state layer selects the 2023-08-11 mention, yet the answer
   stage returns another span from that same session ("take care of the old
   sneakers" instead of "under my bed"). For `6a1eabeb` the answer improved
   from `27:12` to `25:50` (the right value) but EM stays 0 because the gold
   is the verbose "25 minutes and 50 seconds (or 25:50)".
5. **Broad version scoping would be harmful.** Dropping the latest session
   breaks 14 currently correct current-state answers and would fix at most 2
   in the before row set; the executed snapshot pair broke 1 and fixed 1.
   VSR must stay query-conditioned, which is what this implementation does.
6. **Most VSR-relevant memory is current, not historical.** For current rows
   the remaining problem is staleness (16 rows answered from an older
   version), which the historical filter deliberately does not touch.

## Residual

- Snapshot cutoffs are session-date granular, not event-time exact; a later
  session can legitimately narrate an older value, and the snapshot then
  drops the only evidence that explains the change (the candidate note names
  this risk).
- The text-support labels (`later_only`, `prefix_only`) are a lexical
  approximation, not exact provenance; evidence dates come from the row's
  `result.evidence`/`source`.
- The judge is the local proxy, not the independent LLM judge; no model
  server or API credential was available or allowed.
- One run per condition, no `--repeat` determinism run. The harness is
  deterministic on these rows (shuffled is identical), but this is not a
  measured noise interval.
- The snapshot probe has low power: it changes nothing on 203/211 rows, so
  its 1-fixed/1-broke is a small sample.
- The full-500 before numbers are the saved reference row set with the same
  dataset digest, not a rerun at this commit; the 211-row before run was
  rerun in this worktree.
- Oracle slice only; no test-set rows, no training, no scorer changes.

## Verdict

Keep VSR as a leakage audit and version-scope diagnostic, not as an
accuracy lever. Its measured effect on LongMemEval is zero on EM and judge,
slightly negative on F1 (-0.0006 full), with evidence-level later-version
leakage on historical rows reduced 2 -> 1. The next useful step is not more
version scoping but making the selected version's value the answer
candidate: version selection is already right in the cases where the answer
is still wrong.
