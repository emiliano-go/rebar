# Quality screens: keyword-path control/negation gaps and misroute recovery

Worktree `/home/eclipse/Documents/GitHub/rebar-semantic-fixes` (branch `semantic-router-fixes`, HEAD `461afc5` plus this working tree's changes; no commit made by this task). Date 15/12/2026. Artifact `organ/semantic_head.npz` (27-tool/102-class, sha `d60452eb…`) and registry unchanged. Note: another agent was editing `organ/semantic_route.py` and `organ/semantic_autotrain.py` in this worktree while this task ran; the after-run metrics reflect the current working tree (head artifact unchanged).

## 1. Fixes

### Control characters (`core_py/handle_core.py`)
`_control_char_response()` refuses C0/C1 control characters (ord < 0x20 except `\t`, `\n`, `\r`; 0x7f; 0x80–0x9f) with
`{"status":"abstain","reason":"unsupported","note":"control characters are not accepted in a request"}`.
It runs at the top of `HandleCoreMixin.handle()` (before splitting/pending/hostile) and again at the top of `_handle_inner()`, so compound turns, pending writes and direct inner calls cannot route control-char junk. Tabs/newlines/CR stay legal: `plan`/JSON documents and multi-line machine requests still go through. `add milk to my shopping list\n` and `add milk\tto my shopping list` still create `shopping:create`.

### Negation screen (`core_py/handle_core.py`)
The verb set in `_negation_screen` was missing common action verbs. Added: `send, buy, purchase, text, email, call, message, write, post, pause, resume, start, stop, pay, transfer, apply, apply for, rate, review, track, count, share` (registry `verbs` and the existing CRUD verb sets still apply). `"don't send the message to ana"`, `"do not text ana"`, `"never buy eggs again"`, `"do not apply for the backend job"` now return `abstain/unsupported` with note `"that request is negated, so nothing was done"`. Negated non-requests keep their previous no_tool answer: `never mind`, `do not worry`, `don't know`, `not available`, `not sure`; `"never mind"` still declines a pending write.

## 2. Verification

New regression suite `tool_system/semantic_screen_test.py` → `SEMANTIC-SCREEN-OK` (8 gates): control chars refused (with and without `REBAR_SEMANTIC_FALLBACK=1`), tab/newline/CR accepted, newline plan input not refused, negated action verbs refused, all 30 T3 negation negatives refused, negated non-requests unchanged, `never mind` decline works.

Suites (`.venv/bin/python`, `OMP_NUM_THREADS=1`, `taskset -c 3`):
- `semantic_fallback_test.py` → `SEMANTIC-FALLBACK-OK`
- `semantic_screen_test.py` → `SEMANTIC-SCREEN-OK`
- `metamorphic_route_test.py` → `METAMORPHIC-OK`
- `all_tools_test.py` → 0 tool(s) failed
- `answer_contract_test.py` → 0 gate(s) failed
- `tooling_audit_test.py` → 52 checks, 0 failed
- `registry_api_test.py` → 36 gates, 0 failed
- `contacts_test.py` → 3 failures, all date-expectation drift unrelated to routing (`"birthday on Friday"` expects `2026-12-11`, `"to Tuesday"` expects `2026-12-08`; today is Tuesday 15/12/2026). Same phrases are unchanged by this work:
  - `create Pablo -> birthday resolved to 2026-12-11` (date predicate)
  - `confirm -> birthday now Tuesday` (date predicate)
  - `Ana birthday unchanged` (v `2026-12-19` != `2026-12-12`, cascade from the edit)
  These are hard-coded weekday->date expectations; recommend refreshing them to a fixed reference date. The `"never mind"` decline assertion in that suite passes.

### T3 keyword-free handle metrics (before → after)
Before: `research/jepa/pilot/exp/matrix/t3_eval.json` (FINDINGS_t3). After: cache-safe copy `exp/quality_screens/t3_eval_after.json`.

| handle mode | positive tool | action | routed | negative false-route |
|---|---|---|---|---|
| keyword before | 0.000 | 0.000 | 0.059 | 2/64 (negation + control junk) |
| keyword after | 0.000 | 0.000 | 0.059 | **0/64** |
| fallback before | 0.046 | 0.038 | 0.106 | 2/64 |
| fallback after | 0.046 | 0.038 | 0.106 | **0/64** |

After: 30/30 negation negatives abstain `unsupported`; the two handle false routes (`"don't send the message to ana"`, control-char `"add\x00 milk\x07 to my list"`) are gone. Positive handle metrics unchanged.

## 3. Keyword-misroute recovery analysis (`exp/quality_screens/misroute_eval.py`, `misroute_eval.json`)

Captured the keyword router's internal hits via an `_route_finish` subclass and compared with `organ.semantic_route.route()` (chunk-safe; no production routing change). Evidence classes on the 264 T3 keyword misroutes:
- no strong-keyword or tool-name match (A): 210/264
- no strong/name/unique-keyword match (B/C): 87/264
- no strong/name match and single hit (D): 71/264

Grid over evidence rule (A–D) × semantic confidence (0.6/0.75/0.85/0.95) × margin (0.2/0.4/0.6/0.8), overriding only when semantic predicts a different tool:

| rule (best) | T3 recovered | T3 overrides | val keyword-correct lost | val overrides | val recovered | new false routes |
|---|---|---|---|---|---|---|
| A c0.6 m0.2 | 14/264 | 20 | **8** | 8 | 0 | 0 T3 neg / 0 val neg |
| A c0.6 m0.4 | 13/264 | 19 | 8 | 8 | 0 | 0 |
| A c0.75 m0.2+ | 5/264 | 5 | 8 | 8 | 0 | 0 |
| B/C c0.6 m0.2 | 4/264 | 6 | 8 | 8 | 0 | 0 |

**Recommendation: do not implement keyword-misroute override.** The best rule recovers only 5.3% of T3 keyword misroutes (14/264) while overriding 8 keyword-correct val positives and losing all 8 (semantic disagreed with correct keyword 8/8). Precision on val is 0/8; overall it trades 8 real keyword wins for 14 hard-set recoveries. Exact/strong keyword priority stays as-is; `core_py/routing.py` and `core_py/handle_exec.py` were not changed.

## 4. Side finding: `semantic_route.route_many` cache-loss bug (not fixed here; file owned by another agent)
`route_many` fills `_CACHE` (max 512) while embedding and then builds its output by reading `_CACHE` after all batches. For >512 distinct normalized inputs the earliest entries are evicted and returned as `None`. In T3 eval (`route_many` on 742 texts) ~230 early results were lost, which depressed the reported `semantic_head.route` numbers in FINDINGS_t3 (tool 0.184 / action 0.137 / routed 0.243). A cache-safe chunked call gives **0.242 / 0.181 / 0.317** (negative FRR unchanged 1/64). Fix: keep per-input results in a local list/dict while computing and only use `_CACHE` for lookup; handle calls `route()` singly so the handle metrics above are unaffected.

## 5. Changed files
- `core_py/handle_core.py` (control screen + negation verbs)
- `tool_system/semantic_screen_test.py` (new)
- `research/jepa/pilot/REPORT_quality_screens.md`, `research/jepa/pilot/exp/quality_screens/` (scripts/results)
