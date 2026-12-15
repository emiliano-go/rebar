# T4 — typo-free pure semantic paraphrase evaluation and val abstention analysis

Date: 15/12/2026. Worktree: `/home/eclipse/Documents/GitHub/rebar-semantic-fixes`
(branch `semantic-router-fixes`, base `461afc5` + uncommitted quality fixes).
No source edits, no commits. Artifact sha256 prefix `782ac17f…` unchanged
before/after. Temp registry/data only; repo registry untouched.

## Method

- `research/jepa/pilot/exp/matrix/t4_build_eval.py` builds **505 typo-free
  semantic paraphrases** across all 27 registry tools × declared actions
  (101/101 cells have ≥5 queries; 2 topic variants × 6 generic action frames
  per cell, no typo transforms). Topic phrases avoid each tool's keywords,
  strong keywords and nouns where possible; any query the keyword router still
  routes to the gold tool is dropped. Kept keyword outcome: 458 abstain,
  47 misroute. Seed 20261215.
- **74 negatives**: 30 negation, 25 off-topic, 14 junk (incl. control-char
  text, emoji, 120×"a", injection), 5 arithmetic.
- `t4_eval.py` (adapted from `t3_eval.py`) evaluates keyword router,
  dense_route, semantic raw argmax, semantic `route()` policy, and the real
  `ToolCtl.handle` path with `REBAR_SEMANTIC_FALLBACK=0/1` on temp data.
- Caveat: generic frames can produce awkward or semantically sparse sentences
  (e.g. "add the martian" has no tool cue), and some tools are near-synonyms
  (inventory/assets, orders/payments, quotes/contracts). The set is not
  human-validated; treat it as a lower-bound stress test of content-free
  phrasing rather than a natural-distribution estimate.

## Results (505 positives / 74 negatives)

| system | tool top1 | action top1 | routed | cond tool | cond action | neg FRR |
|---|---|---|---|---|---|---|
| keyword router | 0.000 | 0.000 | 0.093 | 0.000 | 0.000 | 32/74 (negation 29/30, off_topic 1/25, junk 2/14) |
| dense_route | 0.006 | 0.000 | 0.248 | 0.024 | 0.000 | 24/74 (negation 21/30, off_topic 3/25) |
| semantic raw argmax | 0.055 | 0.020 | 0.529 | 0.105 | 0.037 | 18/74 (negation 1/30, off_topic 3/25, junk 9/14, arithmetic 5/5) |
| semantic `route()` policy | 0.022 | 0.006 | 0.125 | 0.175 | 0.048 | 4/74 (off_topic 1/25, arithmetic 3/5) |
| real handle, fallback off | 0.000 | 0.000 | 0.028 | 0.000 | 0.000 | 0/74 |
| real handle, fallback on | 0.014 | 0.004 | 0.061 | 0.226 | 0.065 | 0/74 |

Per-action routed accuracy (semantic `route()` conditional on routed):
create tool 0.136/action 0.136 (n=22), edit 0.294/action 0.0 (n=17),
delete 0.091/action 0.0 (n=11), query 0.154/action 0.0 (n=13).

Only `meds` has a non-zero route tool accuracy (0.533, n=15, routed 0.6);
17 of 27 tools have route tool accuracy 0.0. Worst cells (all 0.0 tool,
examples): assets (`add the 4 printers we own in the lab` → facts:create),
books (`add the martian` → shopping:edit), campaigns, contracts
(`remove beta corp's paperwork…` → procedures:delete), employees, goals,
inventory, leave, meetings, expenses, invoices.

Raw model is better than route policy on content-free text (0.055 vs 0.022
tool), but its negative false-route is 18/74 (arithmetic 5/5, junk 9/14) —
the runtime OOD/negation guards remove most of that (FRR 4/74) at the cost of
abstaining on almost everything. Runtime handle negatives are 0/74, so the
gates carried over from T3 hold.

## Old-val positive abstentions on the new artifact

`t4_val_abstain.py` → `t4_val_abstain.json`, real `handle` with
`REBAR_SEMANTIC_FALLBACK=1`, one fresh `ToolCtl` per row on a temp data dir:
600 positive val rows → **243 correct, 55 wrong, 302 abstain** (this is a
single-run handle score on empty archives; prior T1 61 `no_action` + 62
`no_tool` counts used a different accounting and did not include store-driven
abstains).

| reason | n | likely cause | sample |
|---|---|---|---|
| nonexistent | 112 | handler/data state: edit/delete of a record absent in the fresh empty archive; not a routing failure | `already boughht the butter` (shopping edit) |
| no_tool | 63 | routing miss: typo-heavy template text keyword-abstains and semantic route/OOD/threshold also abstains | `we need salt frm the store` (shopping create), `do i need aythhing form the store` (shopping query) |
| no_action | 57 | tool may route but action rules and fallback cannot label it (typo verbs / template phrasing) | `ceeral for the groery run` (shopping create), `insulin dose tkaen at noon` (meds create) |
| no_subject | 48 | parser/value extraction finds no target subject on empty store; handler-level, not routing | `book timme with Elena wednesday at 9:30` (meetings create) |
| no_value | 10 | missing/invalid value extraction (time/number) | `insulin dose taken at 5:4p5m` (meds create) |
| ambiguous | 10 | multiple candidate tools/records | `miilk for the grcoery run` |
| no_record | 2 | query finds nothing in empty store | `how much money wennt out` |

55 wrong: 15 sampled wrong-tool cases dominated by `book time with X` →
books (meetings keyword collision) and typo variants; the rest are
right-tool/wrong-action. Classification: the 130 `no_tool` + `no_action` +
`ambiguous` rows are genuine routing/action misses on typo-heavy template
text; the 112 `nonexistent` + 48 `no_subject` + 10 `no_value` + 2 `no_record`
are mostly empty-store/parser consequences and should not be read as router
errors. Label noise is possible in a minority (template text that does not
determine the intended operation), not established per-row.

## Updated T3 numbers after screens + new artifact

`t3_eval.json` was overwritten with a fresh run against the current tree
(628-query T3 set; FINDINGS_t3.md retains the earlier baseline):

- semantic `route()` policy: tool 0.381 / action 0.280 / routed 0.454 /
  cond tool 0.838 / cond action 0.617 / neg FRR 1/64 (0.016).
- handle fallback (real handle, status-routed accounting): tool 0.024 /
  action 0.019 / routed 0.053 / neg FRR 0/64; keyword-only handle routed
  0.059, neg FRR 0/64.
- Debug note: fallback does fire for T3 positives that `route()` accepts
  (e.g. `change asets to done in my asets` returns assets:edit), but the
  handler answers `abstain/nonexistent` on empty archives, so the
  status-routed metric understates routing coverage; `route()` metrics are
  the cleaner comparison.

## Residual failures / next steps (no fixes applied)

1. Content-free semantic paraphrases are not routed at usable accuracy
   (route tool 0.022 vs raw 0.055); training synthesis still relies on
   tool-adjacent vocabulary and template words. Needs broader semantic
   paraphrases in training or a representation that does not use only the
   final hidden state.
2. Route policy over-abstains relative to raw argmax on T4 (0.125 vs 0.529
   routed); thresholds calibrated on the 6-tool val do not transfer to
   content-free text; arithmetic negatives (5/5 raw) still pass raw policy
   (route FRR 3/5) — OOD guard should cover math/off-topic shapes or add
   arithmetic negatives to the calibration set.
3. 130 val routing/action misses on typo-heavy template paraphrases; OOD
   guard rejects short/odd tokens, route thresholds reject low confidence;
   improving needs better typo-robust representation/training or a separate
   typo-tolerance layer, not more threshold tuning on val.
4. Val handle score is confounded by empty archives (nonexistent/no_subject/
   no_value/no_record); a store-populated evaluation (create first, then
   edit/query/delete) should be the next metric for those actions.

## Repro

```
cd /home/eclipse/Documents/GitHub/rebar-semantic-fixes
OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python research/jepa/pilot/exp/matrix/t4_build_eval.py
OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python research/jepa/pilot/exp/matrix/t4_eval.py
OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python research/jepa/pilot/exp/matrix/t3_eval.py
OMP_NUM_THREADS=1 taskset -c 4 .venv/bin/python research/jepa/pilot/exp/matrix/t4_val_abstain.py
```

Artifacts: `t4_queries.json`, `t4_eval.json`, `t4_val_abstain.json`,
`t4_build_eval.py`, `t4_eval.py`, `t4_val_abstain.py` under
`research/jepa/pilot/exp/matrix/`.
