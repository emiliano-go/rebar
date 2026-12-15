# T1 — widest routing matrix, 27-tool registry (report only)

Date: 15/12/2026. Scope: connect-and-test phase; no source fixes applied.
Harness: `research/jepa/pilot/exp/matrix/{t1_eval.py,t1_policy.py,t1_policy_val.py}`,
JSON outputs alongside. All runs CPU-only, `OMP_NUM_THREADS=1`, `taskset -c 2`.

Safety: the repository registry and shipped artifact were never written.
Hashes before/after: `tool_system/rebartools/tools_registry.json`
`4dc524ff6a98…`, `organ/semantic_head.npz` `ee44d93773ee…` (unchanged).
Temp registry copies (`REBAR_REGISTRY_FILE`) and temp data roots
(`REBAR_DATA_ROOT`) were used for every real `ToolCtl` run; only temp
artifact copies were retrained/swapped.

## What was tested

1. `update_status` / full-registry retrain with the shipped 6-tool artifact.
2. A forced 27-tool artifact (gates relaxed only to obtain a candidate for
   evaluation; produced in 56.2 s, `t1_artifacts/forced_27.npz`).
3. 505 generated positive queries covering all 27 tools and every declared
   action, plus 30 negatives (`t1_queries.json`).
4. Real-path policy comparison through `ToolCtl.handle`:
   - val split, shipped 6-tool artifact, keyword-only vs `REBAR_SEMANTIC_FALLBACK=1`;
   - 27-tool matrix, `keyword-only` vs fallback.
5. End-to-end register/unregister of a synthetic `gadgets` tool against an
   up-to-date 27-tool artifact, with `REBAR_SEMANTIC_AUTOROUTE=1`.
6. Subset refusal: artifact covers 27 tools, live registry has 6.

## 1. Coverage: the default retrain cannot start

`update_status(27 tools, shipped artifact)`:
- covered tools: 6 (`shopping, expenses, meetings, meds, books, facts`)
- missing tools: 21
- missing actions on covered tools: 10 (`books/expenses/facts/meds/meetings`)
- **missing classes: 88**, but `DEFAULT_GATE_CONFIG["max_new_classes"] = 64`
- hence `retrain()` with defaults returns `rejected` in 0.0 s:
  `too many missing classes: 88 > 64`.

## 2. Forced full-registry retrain is rejected by the gates

With `max_new_classes=200` and default gates: wall 55.4 s, status `rejected`.
- val all-row top-1 0.7943 < baseline 0.8100
- val abstain on positives **0.7400 > 0.30** (tau=0.90, margin_tau=0.90 from
  train-only grouped CV over 102 classes; routed only 156/600 positives)
- new-tool held-out synthetic: top-1 0.7987, recall@3 0.9545 (would pass)

With every gate relaxed (analysis-only, `forced_27.npz`): swaps in 56.2 s,
same val metrics, `tau=0.90 / margin_tau=0.90`.

## 3. Matrix quality on the forced 27-tool artifact (505 positives)

| scoring | tool top-1 | tool:action | conditional action | abstain | wrong tool | right tool / wrong action |
|---|---|---|---|---|---|---|
| raw argmax (no guards/thresholds) | **0.808** | **0.517** | 0.588 | 0.121 | 36 | **147** |
| runtime policy, artifact τ=0.90/0.90 | 0.030 | 0.030 | 1.000 | **0.970** | 0 | 0 |
| analysis policy, τ=0.30/0.10 | 0.671 | 0.463 | 0.670 | 0.309 | 10 | 105 |

Per action (raw): create 0.864 tool / 0.400 action (n=125); edit 0.898 / 0.625
(128); delete 1.000 / 0.790 (100); query 0.934 / 0.571 (91).

Per tool (raw, tool/action, n): assets .90/.55 20; books .75/.40 20;
campaigns .85/.60 20; contacts .667/.333 15; contracts .80/.50 20;
crm .667/.467 15; employees .80/.533 15; expenses .90/.55 20;
facts .90/.50 20; goals .90/.55 20; inventory .90/.60 20; invoices .90/.60 20;
issues .80/.467 15; jobs .533/.40 15; leave .75/.50 20; meds .667/.333 15;
meetings .70/.45 20; messages .867/.467 15; orders .85/.55 20;
payments .90/.60 20; procedures .85/.60 20; projects .85/.55 20;
quotes .85/.50 20; shipments .85/.60 20; shopping .45/.35 20;
subscriptions .90/.60 20; travel .95/.65 20.

Failures are dominated by right-tool/wrong-action (`147/505`), not wrong tool
(`36/505`). Example: `"add 25 dollars to my invoices"` → invoices:query;
`"cancel equipment in my assets"` → assets:edit; `"put assets on my assets"` →
assets:edit. (Some held-out patterns are awkward English, see data caveat.)

## 4. Negatives

| scoring | false routes / 30 |
|---|---|
| raw argmax (bypasses normalization guards) | 9 (includes empty/`???` — harness artifact) |
| runtime policy, artifact τ=0.90/0.90 | **0** |
| analysis policy, τ=0.30/0.10 | 4 (`never remove milk…`, empty, spaces, `???`) |

The runtime path rejects empty/too-short text before scoring, so the real
policy number is the 0 row; the raw row shows the model itself is not calibrated
for negation or junk (e.g. `"never remove milk from my shopping list"` →
shopping:delete, `"what time is it in tokyo"` → crm:query).

## 5. Real fallback path — 700-row val split, shipped 6-tool artifact

`ToolCtl.handle`, isolated registry/data, keyword-only vs
`REBAR_SEMANTIC_FALLBACK=1`:

| policy | tool top-1 | tool:action | routed positives | false route (100 neg) | ms/query |
|---|---|---|---|---|---|
| keyword-only | 0.177 | 0.175 | 0.225 | 0 | 1.0 |
| keyword + fallback | **0.293** | **0.277** | **0.378** | 0 | 7.3 |

- keyword abstained with no tool on 465/600 positives → fallback recovered the
  same tool on **70**, fixed tool+action on **61**;
- fallback never changed a keyword hit (0) and lost no correct keyword tool (0);
- keyword abstain reasons on positives: `no_tool` 191, `no_action` 181,
  `no_subject` 45, `nonexistent` 37, `no_record` 6, `ambiguous` 5. Only the
  `no_tool` class is reachable by the fallback.

So the connection works and is conservative; its ceiling is low because most
failures are action/value/record failures, not missing tools.

## 6. 27-tool matrix through the real fallback path

Keyword-only and fallback were identical: tool 0.364, action 0.313,
routed 0.364, false route 3/30, 0 exceptions. Reason: every generated positive
contains a tool keyword, so keyword never returns "no tool" (`no_tool = 0`);
the 321 abstentions are `no_action` 202, `nonexistent` 47, `ambiguous` 37,
`no_subject` 11, `unsupported_field` 9, `no_value` 15 — none reachable by the
tool-only fallback. Fallback latency overhead when it does fire: ~7 ms/query.

## 7. End-to-end register / unregister with auto-retrain

Starting from an up-to-date 27-tool artifact (forced), `register_tool("gadgets")`
(full spec with archive/id_prefix) succeeded, status became `needs_retrain`
(`missing_tools: ["gadgets"]`), `schedule_update` ran for **38.85 s** and was
**rejected**:
- val all-row 0.7657 < baseline 0.7943
- val conditional 0.9043 < baseline 0.9167
- val abstain on positives **0.8433 > 0.30**

Result: the artifact stayed stale, `route()` for `gadgets` returned None, and
the old tools were also unroutable under the forced artifact's τ=0.90. After
`unregister_tool("gadgets")`, `update_status` returned `up_to_date` (the stale
artifact's digest matches the original 27-tool registry again) and no new job
ran. Registry and default artifact hashes unchanged.

A second end-to-end attempt with the shipped 6-tool artifact could not register
because the live registry has 21 missing tools: the init hook scheduled a job
immediately and it was rejected with `too many missing classes: 88 > 64`.

## 8. Subset refusal — PASS

Artifact with 27 tools, live registry restricted to 6:
`"what is in my invoices"` → None when `tools=6` (was `invoices:query` with 27);
`"add milk to my shopping list"` → shopping:create in both. The live-registry
guard behaves as designed.

## Failure list

**Blockers (connection cannot deliver a working 27-tool or add-a-tool flow):**
- B1 `max_new_classes=64` vs 88 missing classes: default full-registry retrain
  rejects instantly. Repro: `update_status(at.load_tools(), art)` then
  `retrain(..., gate_config=None)`.
- B2 forced full retrain rejected for val abstention 0.74 (τ=0.90/0.90 chosen on
  102-class train CV). The candidate routes only 156/600 old-val positives.
  Repro: `retrain(..., gate_config={"max_new_classes":200})`.
- B3 add-one-tool retrain is also rejected (val abstain 0.8433, top-1 0.7657 <
  baseline), so a newly registered tool never becomes routable; 38.85 s CPU per
  attempt. Repro: `register_tool(gadgets)` with `REBAR_SEMANTIC_AUTOROUTE=1`
  against `forced_27.npz`.
- B4 fallback only covers `no_tool`: 321/505 matrix positives and 181/600 val
  positives fail later (`no_action`, `no_value`, `nonexistent`), so learned
  action cannot repair them even when the tool is right.
- B5 artifact produced by full retrain is unusable at runtime: its CV thresholds
  (0.90/0.90) abstain on 97% of positives; the fallback therefore almost never
  fires. Calibration is the blocker, not the classifier.

**Model-quality:**
- M1 action accuracy 0.517 raw / 0.588 conditional; 147/505 right-tool/
  wrong-action. Worst: shopping .45/.35, jobs .533/.40, books .75/.40.
- M2 model is not negation/junk calibrated: raw false routes 9/30
  (`never remove milk…`, `what time is it in tokyo`, `hello`); runtime guards
  hide this for empty/short but not for negations.
- M3 unseen tool names misroute under relaxed thresholds: `add sprocket to my
  gadgets` → procedures:create (0.405).

**Data / harness:**
- D1 generated matrix queries contain tool keywords, so keyword never abstains
  on tools (`no_tool = 0`); the fallback cannot be exercised on this set. Need a
  keyword-free paraphrase set (paraphrase battery / held-out val) for 27 tools.
- D2 some held-out patterns are unnatural (`put assets on my assets`), inflating
  wrong-action counts; label by construction, not by a human reading.
- D3 raw-argmax negatives include empty strings because that scoring bypasses
  `normalize_text`; policy metrics through `route()` are the valid ones.
- D4 `register_tool` requires a complete spec (archive/id_prefix); first attempt
  with a minimal spec returned `no_tool` (harness note, not a bug).

## Fix plan (not applied)

1. **Scale the class cap.** Make `max_new_classes` derive from the registry
   (e.g. sum of declared actions + margin) or add registry-sized auto-retrain
   chunking, so 88 classes is not an automatic reject.
2. **Calibrate thresholds for a growing class space.** Preserve the old head's
   thresholds when adding classes, or calibrate per existing/new class; add a
   routed-rate floor gate (e.g. abstain-on-positives ≤0.30 measured on the old
   val and on new-tool held-out), and reject τ/margin pairs that abstain on
   >X% of train positives. Prefer argmax-with-margin over absolute probability
   for 100-class heads.
3. **Gate on old-class accuracy only** when classes grow: restrict the val gate
   to classes the old artifact covered, instead of demanding the absolute
   all-class top-1 stay above baseline. Add a separate new-class gate.
4. **Incremental add path.** Train only the new class rows and append them to
   `W`/`b`, keeping old rows fixed, then re-fit only the new thresholds; avoid
   retraining the whole head for one tool. (Or train on cached features with
   frozen old weights + a bias correction.)
5. **Extend fallback scope deliberately or not at all.** If learned action may
   repair `no_action`, gate it: keyword tool retained, learned action adopted
   only when confidence/margin clear and no explicit verb disagrees; measure
   against the 181 no_action val rows. Otherwise document the current limit.
6. **New-tool negatives and paraphrases.** Add negation/off-topic negatives to
   the synthetic retrain set (currently only old-val negatives) and a
   keyword-free paraphrase set per tool for evaluation; gate false-route on both.
7. **Swap visibility test.** The successful-swap path (reset_cache after
   `os.replace`) was never reached in this matrix because every gate rejected;
   once B2/B3 are fixed, test that a running process picks up the new artifact
   without restart.
8. **Telemetry.** Expose `update_status`/`job_status` rejection reasons in the
   registry response or a status endpoint so an operator sees "auto-retrain
   rejected: val abstain 0.84" instead of a silent stale head.

## Exact commands

```
.venv/bin/python research/jepa/pilot/exp/matrix/t1_eval.py        # matrix + per-tool/action
.venv/bin/python research/jepa/pilot/exp/matrix/t1_policy.py      # 27-tool keyword vs fallback
.venv/bin/python research/jepa/pilot/exp/matrix/t1_policy_val.py  # 700-row val keyword vs fallback
# retrain probes and e2e are inline in the session log; artifacts:
# research/jepa/pilot/exp/matrix/t1_artifacts/{forced_27.npz,forced_27_tau030.npz,force_retrain_result.json}
```

Numeric summary: 27 tools, 88 missing classes, 102-class candidate; raw
tool 0.808 / action 0.517; artifact-τ policy abstains 97%; val fallback
17.7→29.3 tool accuracy, 61 fixed, 0 overrides, 0 false routes; full retrain
rejected (abstain 0.74); add-one-tool rejected after 38.85 s (abstain 0.8433);
subset refusal passes; repo hashes unchanged.
