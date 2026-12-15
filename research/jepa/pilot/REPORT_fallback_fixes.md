# Semantic fallback fixes: B6 OOD guard, B4 no_action action recovery, S1 hot head reload

Worktree: `/home/eclipse/Documents/GitHub/rebar-semantic-fixes` (branch `semantic-router-fixes`).
No commits made. Main checkout untouched. Other agent's files (`organ/semantic_autotrain.py`,
`core_py/registry_api.py`, `tool_system/rebartools/tool_ctl.py`, `organ/semantic_head.npz`,
`tool_system/semantic_autotrain*_test.py`) were not modified by this work.

Changed files:
- `organ/semantic_route.py`
- `core_py/handle_exec.py`
- `tool_system/semantic_route_test.py`
- `tool_system/semantic_fallback_test.py`
- this report; scratch `research/jepa/pilot/exp/fixes/{measure_val.py,val_metrics.json}`

All commands run with `taskset -c 1 OMP_NUM_THREADS=1 .venv/bin/python` from the worktree root.
Artifact under test: `organ/semantic_head.npz` sha256 `ee44d93773ee7e59…` (6 tools, 14 classes,
tau 0.54 / margin_tau 0.32), unchanged by these runs.

## B6 — OOD text guard (`organ/semantic_route.py`)

Added `_text_low_quality(norm)` and call it from both `route()` and `route_many()` alongside
the existing empty/short/long/negation guards:
- >= 8 alphabetic characters (`MIN_ALPHA_CHARS`)
- >= 4 distinct letters (`MIN_DISTINCT_LETTERS`)
- busiest character <= 0.5 of the compact (space-free) text (`MAX_SINGLE_CHAR_SHARE`)
- alphanumeric share >= 0.6 of the compact text (`MIN_ALNUM_SHARE`)

Calibration from `research/jepa/data/val.jsonl` positives after `normalize_text`: min 13
letters, min 10 distinct letters, max single-char share 0.304, min alnum share 0.857.
The bounds sit below those minima; all 600 val positives pass the guard (accuracy gates
below unchanged).

Before/after on direct `route()` and through the real ToolCtl fallback:
- `route("a"*120)` was a routed `books` prediction (conf 0.9998); now `None`.
- `route("🙂🙂🙂")` was a routed `expenses` prediction (conf 0.646); now `None`.
- `route("123456")` / `"aaaaaaaa"` → `None`; `route_many` returns `[None, None, None]`.
- `handle("a"*120)` / `handle("🙂🙂🙂")` with `REBAR_SEMANTIC_FALLBACK=1` now return
  `{"status":"abstain","reason":"no_tool"}` (previously `pending_confirm`/books and
  `no_value`/expenses respectively).
- Existing low-confidence junk gate ("the sky is blue", "SQL", "JSON", ...) still abstains.
- Trade-off: the fallback won't route very short texts (e.g. "add milk" has 7 letters);
  the keyword router still handles commands it covers, and this is conservative by design.

## B4 — no_action action recovery (`core_py/handle_exec.py`)

Rule implemented: `_semantic_action_fallback(text, tool)` is consulted only when
`REBAR_SEMANTIC_FALLBACK=1`, the keyword router itself returned the current `tool`
(`_keyword_route_tool == tool`; not correction, not `_stmt`, not a tool adopted earlier by the
no_tool fallback), and rule-based action classification yielded `None` (the main `no_action`
branch). It adopts **only the learned action** and only when:
- the learned tool equals the keyword tool,
- the learned action is declared in that tool's `actions`,
- the semantic module is available; any exception/absence/invalid result keeps the old
  `no_action` response unchanged.
It never changes the tool here. The earlier typo'd-delete special-case refusal (action == "query"
with a "from" shape) is an explicit rule refusal, not rule action `None`, and was left as is.
The route call structure was refactored to keep the previous short-circuiting (correction
still avoids calling `self.route`; keyword route is still called once per handle).

Val measurement (`research/jepa/pilot/exp/fixes/measure_val.py`, isolated registry/data,
700 rows: 600 positives / 100 negatives, through the real `ToolCtl.handle`):

| policy | tool acc | action acc | cond. action | routed rate | false route | mean ms/q |
|---|---|---|---|---|---|---|
| keyword only | 0.177 | 0.175 | 0.778 | 0.225 | 0/100 | 5.5 |
| old fallback (T1 `t1_policy_val.json`, before B4) | 0.293 | 0.277 | 0.731 | 0.378 | 0/100 | 7.29 |
| **new fallback (B4 + B6 + S1)** | **0.398** | **0.372** | **0.766** | **0.485** | **0/100** | 24.46 |

B4 breakdown on the 181 keyword `no_action` positives:
- keyword tool kept: 181/181; tool changed: 0
- action recovered and matches the gold action: **54/181** (`no_action` abstains drop 181 -> 61)
- new false routes on the 100 negatives: 0 (overall false-route 0/100)
- keyword-had-tool rows changed by fallback: 0; correct keyword tools lost: 0
- from the 465 keyword-abstained positives, 133 same-tool recoveries / 118 tool+action fixes
  (includes the no_tool fallback plus B4 recoveries now counted as routed).
- Mean latency rises because the 181 no_action rows now each pay one semantic pass (~15 ms);
  keyword-hit rows still pay nothing for the fallback.

`no_action` rows that still abstain (61) are semantic abstains, different-tool predictions,
or undeclared actions — expected under the conservative rule.

## S1 — artifact swap reload without reset_cache (`organ/semantic_route.py`)

Added `_head_sig(path) = (path, st_mtime_ns, st_size, st_ino)` and `_refresh_head_locked`.
`_ensure_locked()` on every call:
- steady state: one `os.stat` of the head path while holding `_LOCK` (no reload);
- if the path or stat identity changed: reload only the head (W/b/mu/sd/classes/meta and
  policy) against the existing model/hook, clear the route cache; validate the new artifact
  with `_load_head` and `_verify_ckpt_binding`;
- if the new artifact is missing/corrupt/mismatched: fail closed (`_drop_state()`), so
  `available()` is False and `route()` returns None.

Checks: in-process swap (copy artifact, os.replace with a zeroed 14x256 head + tau 0.999):
route changes from a hit to None with `_load_head` called exactly once after the swap and
zero times while the file is unchanged; a cross-process test (subprocess loads and routes,
parent atomically replaces the artifact, subprocess routes again) sees None without
`reset_cache()`. Existing missing/corrupt/ckpt-mismatch/tampered-class/legacy/feature-spec
fail-closed gates still pass. Steady-state overhead is the stat only; route p50 latency gate
still passes.

## Test runs (all exit 0)

```
OMP_NUM_THREADS=1 taskset -c 1 .venv/bin/python tool_system/semantic_route_test.py
  -> SEMANTIC-ROUTE-OK  (4 added gates: OOD junk, route_many OOD, in-process swap,
     cross-process swap; all previous gates pass)

OMP_NUM_THREADS=1 taskset -c 1 .venv/bin/python tool_system/semantic_fallback_test.py
  -> SEMANTIC-FALLBACK-OK  (24 gates: previous 16 + B4 x7 + B6 x1)

OMP_NUM_THREADS=1 taskset -c 1 .venv/bin/python tool_system/metamorphic_route_test.py
  -> METAMORPHIC-OK
OMP_NUM_THREADS=1 taskset -c 1 .venv/bin/python tool_system/all_tools_test.py
  -> 0 tool(s) failed
OMP_NUM_THREADS=1 taskset -c 1 .venv/bin/python tool_system/answer_contract_test.py
  -> ANSWER-CONTRACT-DONE, 0 gate(s) failed
OMP_NUM_THREADS=1 taskset -c 1 .venv/bin/python tool_system/tooling_audit_test.py
  -> 52 checks, 0 failed
OMP_NUM_THREADS=1 taskset -c 1 .venv/bin/python tool_system/registry_api_test.py
  -> REGISTRY-API-DONE fail=0 (36 gates)
```

## Residual risks

- OOD thresholds are innermost-distribution bounds: very short legitimate requests (under 8
  letters) that keyword routing misses will not be recovered by the fallback.
- The 61 remaining no_action rows and 62 no_tool positives still abstain; the artifact remains
  the 6-tool head, so tools outside it cannot be routed by the fallback.
- B4 increases mean latency on abstaining traffic (~24.5 ms vs ~7.3 ms before) because each
  keyword `no_action` row now pays a semantic forward; keyword-hit latency is unchanged.
- Reload detection uses stat identity (path, mtime_ns, size, inode) per call; an in-place
  rewrite preserving all of those would not trigger a reload (atomic `os.replace` changes the
  inode/mtime).
- The head reload path preserves the loaded model; switching `REBAR_SEMANTIC_CKPT` for a valid
  different checkpoint is still rejected by the binding check unless the state was reset.
- Other agent's files and artifact were not touched; if the artifact is regenerated to 27 tools,
  these tests pick a route-able probe dynamically and remain artifact-shape agnostic where
  applicable.
