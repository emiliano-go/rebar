# T3 findings: keyword-free paraphrase evaluation and negative hardening

Worktree: `/home/eclipse/Documents/GitHub/rebar-semantic-fixes` (branch `semantic-router-fixes`, HEAD `63392b8`). Date 15/12/2026. No commit made (parent commits).
Artifact used: `organ/semantic_head.npz` (27-tool/102-class head, sha256 `d60452eb28f8c12531ddab33be59994a89cb61c0ba29531b0bf7c4ea3067cafc`, unchanged).

## 1. Keyword-free evaluation set (`t3_build_eval.py` -> `t3_queries.json`)

- 27 registry tools x declared actions = 101 cells; **678 positive queries**, **64 negatives** (30 negation, 20 off-topic, 14 junk).
- Generated from registry phrasing templates plus held-out patterns filled with deterministic values, then transformed with `tool_system/paraphrase_battery.py` (wrapper, synonym verb, structural rewrite, typo, word order; 0-3 transforms plus extra typo). Deterministic seed `20261215`.
- Filter: keep only texts where `ToolCtl.route(text)` does NOT return the gold tool. Keyword outcome of kept positives: **402 abstain, 264 misroute to another tool, 12 ambiguous** (ambiguous counted as abstain in eval).
- Coverage: **83/101 cells have >=5 queries**, **4 cells have 0**; cells <5: `crm/edit=1, crm/query=0, inventory/edit=4, inventory/delete=3, jobs/query=2, meds/edit=3, meds/query=3, meetings/create=2, meetings/delete=1, meetings/query=0, messages/edit=1, shopping/delete=1, shopping/query=1, subscriptions/create=4, subscriptions/edit=2, subscriptions/delete=0, subscriptions/query=0, travel/query=2`.
- Caveat: because registry phrasing embeds keywords and the keyword router tolerates a one-slip typo, most kept paraphrases are typo-heavy or cross-keyword collisions ("new etry in my shhopping: bred"; "add a del: globex worth 25 dollars" -> expenses). This is a hard keyword-free set, not a clean semantic-paraphrase benchmark.

## 2. Overall results

| router | pos n | tool top1 | action top1 (joint) | routed | cond tool | cond action | recall@3 | neg false-route | neg rate |
|---|---|---|---|---|---|---|---|---|---|
| keyword `ToolCtl.route` | 678 | 0.000 | n/a | 0.389 | - | - | - | 32/64 | 0.500 |
| dense_route | 678 | 0.487 | n/a | 0.535 | 0.909 | - | 0.892 | 24/64 | 0.375 |
| semantic raw argmax | 678 | 0.516 | 0.320 | 0.745 | 0.693 | 0.430 | 0.872 | 18/64 | 0.281 |
| semantic `route()` (guards+policy) | 678 | 0.184 | 0.137 | 0.243 | 0.758 | 0.564 | n/a | 1/64 | 0.016 |
| handle, `REBAR_SEMANTIC_FALLBACK` off | 678 | 0.000 | 0.000 | 0.059 | 0.000 | 0.000 | n/a | 2/64 | 0.031 |
| handle, `REBAR_SEMANTIC_FALLBACK=1` | 678 | 0.046 | 0.038 | 0.106 | 0.431 | 0.361 | n/a | 2/64 | 0.031 |

Keyword and dense predict no action (n/a). Keyword positive top1 is 0 by construction (keyword-free filter). `handle_*` is the real `ToolCtl.handle()` path on a temp copy of registry/data.

### Per action (positives)

| action | n | route tool | route action | route routed | raw tool | raw action | raw routed |
|---|---|---|---|---|---|---|---|
| create | 152 | 0.786 | 0.667 | 1.000 | 0.645 | 0.342 | 1.000 |
| delete | 124 | 0.882 | 0.608 | 1.000 | 0.863 | 0.605 | 1.000 |
| edit | 132 | 0.447 | 0.237 | 1.000 | 0.492 | 0.250 | 1.000 |
| query | 97 | 0.882 | 0.735 | 1.000 | 0.825 | 0.588 | 1.000 |

### Per tool: raw model vs guarded route

| tool | n | raw tool | raw action | route tool | route action | route routed |
|---|---|---|---|---|---|---|
| assets | 32 | 0.750 | 0.375 | 0.000 | 0.000 | 0.000 |
| books | 32 | 0.312 | 0.188 | 0.000 | 0.000 | 0.000 |
| campaigns | 30 | 0.300 | 0.167 | 0.000 | 0.000 | 0.000 |
| contacts | 24 | 0.333 | 0.333 | 0.000 | 0.000 | 0.000 |
| contracts | 32 | 0.438 | 0.312 | 0.000 | 0.000 | 0.000 |
| crm | 8 | 0.500 | 0.500 | 0.000 | 0.000 | 0.000 |
| employees | 24 | 0.167 | 0.125 | 0.000 | 0.000 | 0.000 |
| expenses | 32 | 0.844 | 0.188 | 0.406 | 0.156 | 0.406 |
| facts | 32 | 0.656 | 0.438 | 0.219 | 0.219 | 0.219 |
| goals | 32 | 0.656 | 0.438 | 0.375 | 0.312 | 0.406 |
| inventory | 23 | 0.391 | 0.174 | 0.087 | 0.000 | 0.130 |
| invoices | 29 | 0.379 | 0.276 | 0.172 | 0.138 | 0.172 |
| issues | 23 | 0.261 | 0.217 | 0.087 | 0.087 | 0.261 |
| jobs | 14 | 0.357 | 0.357 | 0.214 | 0.214 | 0.357 |
| leave | 32 | 0.406 | 0.344 | 0.312 | 0.250 | 0.312 |
| meds | 14 | 0.571 | 0.500 | 0.429 | 0.357 | 0.643 |
| meetings | 11 | 0.182 | 0.182 | 0.091 | 0.091 | 0.091 |
| messages | 15 | 0.400 | 0.267 | 0.200 | 0.200 | 0.333 |
| orders | 32 | 0.594 | 0.469 | 0.188 | 0.188 | 0.344 |
| payments | 32 | 0.656 | 0.438 | 0.250 | 0.219 | 0.312 |
| procedures | 32 | 0.625 | 0.438 | 0.156 | 0.125 | 0.281 |
| projects | 32 | 0.500 | 0.219 | 0.125 | 0.125 | 0.344 |
| quotes | 32 | 0.594 | 0.344 | 0.281 | 0.188 | 0.344 |
| shipments | 32 | 0.688 | 0.406 | 0.344 | 0.281 | 0.438 |
| shopping | 18 | 0.500 | 0.111 | 0.333 | 0.111 | 0.500 |
| subscriptions | 6 | 0.833 | 0.833 | 0.167 | 0.167 | 0.167 |
| travel | 23 | 0.739 | 0.348 | 0.478 | 0.261 | 0.522 |

Worst raw tools: employees .17/.12, meetings .18/.18, issues .26/.22, campaigns .30/.17, books .31/.19. The strict route policy abstains almost everything on this set (0 tool accuracy on 10 tools).

## 3. Failure examples (positives)

Semantic `route()` failures sampled from `t3_eval.json`:
```
i finished taxi in my epxensses | want=['expenses', 'edit'] got=['expenses', 'query'] (right_tool_wrong_action)
chage coffee to donee in my exenses | want=['expenses', 'edit'] got=['expenses', 'query'] (right_tool_wrong_action)
cancl cofee in my exppenes | want=['expenses', 'delete'] got=['expenses', 'query'] (right_tool_wrong_action)
cancel phone in my expness | want=['expenses', 'delete'] got=['expenses', 'query'] (right_tool_wrong_action)
wipe coffee fromm my expesnes | want=['expenses', 'delete'] got=['expenses', 'query'] (right_tool_wrong_action)
cancel coffee in my expensses | want=['expenses', 'delete'] got=['expenses', 'query'] (right_tool_wrong_action)
do i haave any phone in my exxpeness | want=['expenses', 'query'] got=['expenses', 'edit'] (right_tool_wrong_action)
whciih coffee are in my expensess | want=['expenses', 'query'] got=['expenses', 'edit'] (right_tool_wrong_action)
put gol on my goalss | want=['goals', 'create'] got=['goals', 'edit'] (right_tool_wrong_action)
cancel gaols in my goaals | want=['goals', 'delete'] got=['goals', 'edit'] (right_tool_wrong_action)
```
Raw model failures sampled:
```
pleasse save monitor in my asstes | want=['assets', 'create'] got=['assets', 'delete'] (right_tool_wrong_action)
i need to get monitor for my asstes | want=['assets', 'create'] got=['assets', 'delete'] (right_tool_wrong_action)
put monitor on my assetts | want=['assets', 'create'] got=['assets', 'delete'] (right_tool_wrong_action)
new entry in my assett: laptop | want=['assets', 'create'] got=['subscriptions', 'create'] (wrong_tool)
please save monitor in my assts | want=['assets', 'create'] got=['assets', 'edit'] (right_tool_wrong_action)
i need to get laptop for my asetss | want=['assets', 'create'] got=['assets', 'delete'] (right_tool_wrong_action)
i need to get assees for my asets | want=['assets', 'create'] got=['assets', 'delete'] (right_tool_wrong_action)
update my assts entry for monitor | want=['assets', 'edit'] got=['shopping', 'create'] (wrong_tool)
```

## 4. Negatives: negation screen raw-route vs runtime

| policy | negation (n=30) | off_topic (n=20) | junk (n=14) | total (n=64) |
|---|---|---|---|---|
| keyword `ToolCtl.route` (direct) | 0.967 | 0.050 | 0.143 | 0.500 |
| dense_route (direct) | 0.700 | 0.150 | 0.000 | 0.375 |
| semantic raw argmax (no guards) | 0.133 | 0.150 | 0.786 | 0.281 |
| semantic `route()` (leading-negation + OOD guards) | 0.000 | 0.050 | 0.000 | 0.016 |
| handle keyword only | 0.033 | 0.000 | 0.071 | 0.031 |
| handle fallback on | 0.033 | 0.000 | 0.071 | 0.031 |

Key observations:
- Raw model false-routes 4/30 negations, 3/20 off-topic and 11/14 junk; `route()` guards reduce this to 0/30, 1/20 ("what time is it in tokyo" -> shopping:query) and 0/14.
- Handle runtime false-routes 2/64, identical with fallback off/on: one negation ("don't send the message to ana" -> messages:create) and one control-char junk ("add\x00 milk\x07 to my list" -> shopping:create). Both are keyword-path routes before fallback; fallback adds 0 new false routes. The handle negation screen is narrower than `route()`'s leading-negation regex (misses "don't send ..." on that verb): a residual keyword-path screen gap, not a fallback regression.
- Keyword router direct false-route on negatives is 32/64 (negation 29/30), so runtime screens do essential work; dense_route is worse on negation (21/30).

## 5. Autotrain negative hardening

Changed `organ/semantic_autotrain.py`:
- Added deterministic `_NEGATION_NEGATIVES` (24 negation commands) to `synthesize_spec_examples` negative rows, tagged `subtype: negation`; existing off-topic rows tagged `subtype: off_topic`.
- Retrain now synthesizes negatives for every missing-class retrain (not only brand-new tools), splits one family in `holdout_mod` of negative rows into `neg_holdout`, and scores the candidate head on them.
- New retrain gate: held-out negation/off-topic negatives must have `false_route_rate <= neg_frr_limit` (default 0.05). Negation rows pass through the same leading-negation screen used by runtime `semantic_route.route`, so all 24 are rejected by the serving policy; off-topic rows must be rejected by the head itself. Gate result includes `n`, `false_route`, `false_route_rate`, `raw_model_false_route_rate`, per-subtype counts, limit; failure adds a reason and rejects the candidate.
- Changed `tool_system/semantic_autotrain_test.py`: added a synthesis gate requiring both negation and off-topic negatives, and a retrain gate requiring held-out negation+off-topic negatives to be scored and rejected within the limit.
- Provenance decision: kept the shipped 27-tool artifact unchanged (`sha256 d60452eb28f8c12531ddab33be59994a89cb61c0ba29531b0bf7c4ea3067cafc`). Measured effect on old artifact: raw policy rejects 22/24 negation negatives (2 raw false routes: "don't spend 5 dollars on lunch" -> expenses:create, "do not forget that my wifi is fast" -> facts:create), and the runtime leading-negation screen rejects all 24. Negative hardening therefore applies to future retrains; regenerating the artifact was not needed to change current runtime behavior.

## 6. Suites run after edits (exit 0)

```
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_autotrain_test.py      # SEMANTIC-AUTOTRAIN-OK
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_autotrain_hookup_test.py # SEMANTIC-AUTOTRAIN-HOOKUP-OK
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_route_test.py             # SEMANTIC-ROUTE-OK
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_fallback_test.py          # SEMANTIC-FALLBACK-OK
```

## 7. Failure list / residual risks

- Model quality on keyword-free paraphrases is poor at runtime policy: `route()` tool top1 0.184 / action 0.137 (routed 24.3%, cond tool 0.758, cond action 0.564); raw argmax 0.516/0.320 with recall@3 0.872, so thresholds abstain most of the time. Model/data limitation, not a connection bug.
- Fallback cannot help keyword misroutes: 264/678 positives have keyword route to a different tool, so fallback (keyword None or no_action only) is not consulted. Handle-level tool top1 0.046 / action 0.038 (routed 10.6%) vs semantic `route()` 0.184/0.137 (routed 24.3%).
- Handle runtime false-routes 1/30 negation ("don't send the message to ana") and 1/14 junk (control chars) on the keyword path, same with fallback on/off. Keyword-path screen gap; outside T3 file ownership (handle_exec/semantic_route not edited).
- Keyword-free set is typo-heavy and 18/101 cells have <5 queries (4 cells 0: crm/query, meetings/query, subscriptions/delete, subscriptions/query); treat per-tool numbers for those cells as sparse.
- Retrain negative gate relies on the runtime leading-negation screen for negation rows; raw model may still route some negations (reported as `raw_model_false_route_rate`). Off-topic held-out rows are head-gated. New 24 negation rows are a fixed train-side list, not generated per tool.

## Numeric summary

- Eval set: 678 keyword-free positives (402 keyword abstain, 264 misroute, 12 ambiguous), 64 negatives (30/20/14), seed 20261215; 83/101 cells >=5.
- Semantic head: raw argmax tool 0.516 / joint action 0.320 / routed 0.745 / recall@3 0.872; route() tool 0.184 / action 0.137 / routed 0.243 / cond tool 0.758 / cond action 0.564; route() negative FRR 1/64 (1.6%).
- Keyword router: positive tool top1 0 (by filter), routed 0.389 (all misroutes); negative FRR 32/64. Dense: tool 0.487 / routed 0.535 / recall@3 0.892; negative FRR 24/64.
- Handle: keyword-only tool 0 / action 0 / routed 0.059; fallback tool 0.046 / action 0.038 / routed 0.106; negative FRR 2/64 both modes (fallback adds 0 false routes).
- Negation FRR: raw model 4/30, route() 0/30, handle 1/30; off-topic raw 3/20, route() 1/20, handle 0/20; junk raw 11/14, route() 0/14, handle 1/14.

## Changed/new files (uncommitted in worktree)

- `organ/semantic_autotrain.py` (negation negatives, holdout split, retrain negative gate, synth_info counts)
- `tool_system/semantic_autotrain_test.py` (2 new gates)
- `research/jepa/pilot/exp/matrix/t3_build_eval.py` (new)
- `research/jepa/pilot/exp/matrix/t3_eval.py` (new)
- `research/jepa/pilot/exp/matrix/t3_queries.json` (new, 692 rows)
- `research/jepa/pilot/exp/matrix/t3_eval.json` (new, full metrics/failures)
- `research/jepa/pilot/FINDINGS_t3.md` (this file)

## Exact repro commands

```
cd /home/eclipse/Documents/GitHub/rebar-semantic-fixes
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python research/jepa/pilot/exp/matrix/t3_build_eval.py
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python research/jepa/pilot/exp/matrix/t3_eval.py
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_autotrain_test.py
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_autotrain_hookup_test.py
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_route_test.py
OMP_NUM_THREADS=1 taskset -c 3 .venv/bin/python tool_system/semantic_fallback_test.py
```
