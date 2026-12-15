# T2 — failure, edge, concurrency and security matrix for the two opt-in connections

Run: 15/12/2026, CPU-only, `OMP_NUM_THREADS=1`, `taskset -c 3`, repo `/home/eclipse/Documents/GitHub/rebar`.
Code under test: `REBAR_SEMANTIC_FALLBACK=1` (core_py/handle_exec.py `_handle_route`/`_semantic_fallback`) and
`REBAR_SEMANTIC_AUTOROUTE=1` (core_py/registry_api.py hook + `organ.semantic_autotrain`), with
organ/semantic_route.py, organ/semantic_head.npz (meta v3, sha256 `ee44d937…`).

Scripts / raw outputs (all under `research/jepa/pilot/exp/matrix/`):
- `t2_flag/flag_matrix.py`, `t2_flag/out.txt`
- `t2_fallback/fallback_matrix.py`, `t2_fallback/out.txt`; `t2_fallback/fallback_extra.py`, `t2_fallback/extra.json`
- `t2_autotrain/autotrain_matrix.py`, `t2_autotrain/out.txt`, `t2_autotrain/results.json`; `t2_autotrain/autotrain_more.py`

No repo source, registry file or `organ/semantic_head.npz` was modified. Hashes after the matrix match the start:
`organ/semantic_head.npz` = `ee44d93773ee7e598bb052b7c95a3098b8090ef1c76bb11ba86577ace9beb987`,
`tool_system/rebartools/tools_registry.json` = `4dc524ff6a9805fce723f8f2c4e85e41bca81155a737e54650181415d128ae9c`.

## Verdict

The happy paths work and the fail-closed paths hold, but two blockers and several should-fix failures make the
connections unsafe to enable as-is:

- **B-1 (autotrain):** the shipped artifact covers 6 tools / 13 classes while the live registry has 27 tools / 88
  missing classes (also missing actions on covered tools). `max_new_classes=64` makes the startup job reject every
  time; every `ToolCtl.__init__` with `REBAR_SEMANTIC_AUTOROUTE=1` writes a rejected status and never converges.
- **B-2 (fallback):** with `REBAR_SEMANTIC_FALLBACK=1`, keyword-abstaining junk is routed: 120×`a` →
  `books:create` at p=0.9998 (`pending_confirm`), `🙂🙂🙂` → `expenses:create`. The connection accepts any valid class.
- **S-1:** a swapped artifact is only picked up by the process that swapped it; another process keeps serving the
  stale head indefinitely (cross-process repro below). In-process without `reset_cache()` is also stale.
- **S-2:** unregister-only changes and legacy artifacts never converge: retrain rejects with "no synthetic examples
  could be generated", artifact unchanged, `update_status` stays `needs_retrain` forever.
- **S-3:** a killed background job leaves `autotrain.lock` and status `running`; the next schedule is blocked as
  `already_running` until the 3600 s stale timeout (no PID liveness check).
- **S-4:** `schedule_update()` raises `PermissionError` on an unwritable out dir (direct API contract says never
  raises; `request_update`/registry hook swallows it, so registry is not affected).
- **S-5:** spec-synthesized training texts keep literal braces from unknown placeholders; arbitrary phrasing is
  labelled as the new tool's action (no syntax execution, but a poisoning channel).

## Pass/fail matrix

| # | Area / case | Result | Evidence |
|---|---|---|---|
| 1 | Flags off: no torch, no semantic_route, no autotrain imported | PASS | flag_matrix: `{"torch": false, "semantic_route": false, "autotrain": false}` |
| 2 | Fallback on at init: no torch until first abstain | PASS | init torch false; after first abstain true (flag_matrix; fallback_matrix) |
| 3 | Autoroute on: import of autotrain/route at init | INFO | autoroute_only/both_on import semantic_route+autotrain at init (from startup hook); torch still false until a job retrains |
| 4 | Keyword-hit path overhead with flag on vs off | PASS | 300 calls: 0.255 s off, 0.246 s on (overhead within noise; fallback not called) |
| 5 | Fallback first-call load cost / warm cost | INFO | first abstain handle 0.938 s; warm distinct abstain 12–17 ms; repeat text cached p50 0.8 ms |
| 6 | Missing artifact / corrupt artifact / missing ckpt / ckpt sha mismatch | PASS | each returns `abstain/no_tool` in 3–12 ms, no exception |
| 7 | `route()` raises / returns ghost tool / invalid action / removed live tool | PASS | all return `abstain/no_tool` or leave fallback off; `valid_learned_adoption` works (expenses:query) |
| 8 | Ambiguous keyword result stays `tool_ambiguous`; fallback not called | PASS | fake keyword dict + fake semantic: `reason=tool_ambiguous`, `fallback_called=false` |
| 9 | `_stmt` priority over fallback | PASS | "my bike is blue" → facts, fake fallback calls `[]` |
| 10 | Correction priority | PARTIAL TEST | monkeypatched `_corrected_tool`; fallback called `[]`, but handler returned `abstain` with no route_state — not a clean end-to-end pass, harness limitation noted |
| 11 | Empty / whitespace / control / short / >120 B / 5000 B / JSON / injection / negatives | PASS for keyword screens, **FAIL for junk via fallback** | see B-2; empty/control/translate/never/ignore refused before fallback; 120×`a` and emoji routed by fallback |
| 12 | Stale artifact after swap (same process, no reset) | INFO / failure unless reset | before expenses:query; after swap no reset still expenses:query; after `reset_cache()` no_tool |
| 13 | Cross-process stale head after swap | **FAIL (S-1)** | process A still routes old result after swap; fresh process returns None |
| 14 | Concurrency: 4 threads × 8 handles + reset_cache thread | PASS | no exceptions, 32 results (`abstain/no_tool` ×16, `abstain/unsupported` ×16) |
| 15 | Default artifact vs live 27-tool registry | **FAIL (B-1)** | `needs_retrain`; missing 21 tools + 88 classes; init job rejected `too many missing classes: 88 > 64` |
| 16 | Malformed registrations (missing name, bad name case, path traversal archive, no actions) | PASS | all refused `no_tool`; no files in out dir; no `evil.json` anywhere tested |
| 17 | Register/unregister/denied/injected trigger semantics | PASS (existing suite; not rerun here) | prior agent reported 25 gates `SEMANTIC-AUTOTRAIN-OK`; my matrix only exercised malformed + errors |
| 18 | Unregister-only retrain | **FAIL (S-2)** | rejected "no synthetic examples…" 0.95 s, artifact unchanged, status stays `needs_retrain` |
| 19 | Legacy artifact without registry_digest | **FAIL (S-2)** | retrain rejected 0.11 s; status stays `needs_retrain` |
| 20 | schedule_update twice / stale lock takeover | PASS | lock held → `already_running`; lock 2 h old → steals lock, job runs, lock removed |
| 21 | Job failure (corrupt artifact) | PASS | status `error`, lock removed, artifact bytes untouched |
| 22 | Killed job leaves lock | **FAIL (S-3)** | lock exists, status `running`, next schedule `scheduled=false reason=already_running` |
| 23 | Read-only out dir | **FAIL (S-4)** direct; hook safe | direct `schedule_update` raises `PermissionError`; `request_update` would catch |
| 24 | Rollback | PASS | `restored`, artifact equals backup |
| 25 | Digest stability across dict/tool order | PASS | shuffled keys/tool order → equal digest |
| 26 | Brace placeholders in spec | **FAIL (S-5)** low-severity | 4/26 synthetic rows contain literal `{__class__}`/`{x}`; no execution, no crash |
| 27 | Huge spec (200 actions, 500 phrasing templates) synthesize | INFO | 1600 rows in 0.009 s; retrain would reject >64 missing classes before synthesis |
| 28 | Repeated `ToolCtl.__init__` with autoroute + stale artifact | **FAIL (B-1)** | every init re-schedules the same rejected job (status.json rewritten) |

## Failure details with repro

### B-1 — default auto-init can never converge on the real registry
Repro: `.venv/bin/python -c 'import json,sys; sys.path.insert(0,"."); from organ import semantic_autotrain as at; tools=json.load(open("tool_system/rebartools/tools_registry.json"))["tools"]; print(at.update_status(at._as_tool_map(tools), "organ/semantic_head.npz"))'`
Result: `status=needs_retrain`, `missing_tools=[21 tools]`, `missing_actions={books:[delete,edit], expenses:[delete,edit], facts:[delete,edit,query], meds:[edit], meetings:[delete,edit]}`, `missing_classes` 88 long.
`REBAR_SEMANTIC_AUTOROUTE=1` + `ToolCtl(...)` in a subprocess wrote `out/status.json`:
`{"state":"rejected","reasons":["too many missing classes: 88 > 64"]}`.
Category: autotrain configuration/coverage. Every init writes a rejected status, so noisy but no artifact change; the
full-registry coverage target is unreachable with the default gate config.

### B-2 — fallback routes non-language junk
Repro (fresh `ToolCtl`, default artifact and model):
- `REBAR_SEMANTIC_FALLBACK=1` then `handle("a"*120)` → `{"status":"pending_confirm","tool":"books"}`; direct
  `semantic_route.route` gave `{"tool":"books","action":"create","confidence":0.9998,"margin":0.9996}`.
- `handle("🙂🙂🙂")` → `{"status":"abstain","reason":"no_value","tool":"expenses"}` (`route` predicted expenses:create
  p=0.646).
With flag off both return `abstain/no_tool` (keyword abstains). "shopping list" etc. are keyword hits, unaffected.
Category: connection gap — `_semantic_fallback` adopts any schema-valid (tool in registry, action declared) prediction;
there is no OOD/sanity guard, and the calibrated thresholds pass these inputs. Severity: blocker for enabling fallback.

### S-1 — stale head after artifact swap (across processes; in-process without reset)
Repro: temp copy of artifact, route `"sppending on txi so far"` (keyword abstains; head returns expenses:query).
Replace the artifact with the same matrix and `decision_policy tau=0.999/margin_tau=0.999`:
- in-process, no `reset_cache()`: still expenses:query; after `reset_cache()`: `no_tool`
- long-lived process A: prints expenses:query before and after the swap; fresh process: `None`
`_notify_runtime_reload` only resets the module in the swapping process. Category: autotrain/connection reload design.
Fix direction: stat/mtime/size or digest check on each route (cheap) or a cross-process reload marker; document.

### S-2 — removal / legacy never converge
Repro: temp artifact; `retrain(tools_without_facts, ...)` where `tools_without_facts` matches the artifact's actions:
`status=rejected`, `reasons=["no synthetic examples could be generated for the missing tools/actions"]`, wall 0.95 s,
artifact byte-identical; `update_status` after: `needs_retrain` (digest mismatch, no missing classes).
Legacy artifact (remove `registry_digest` from meta) with matching 6-tool tools: same rejection, 0.11 s.
Additionally retrain computes `classes = sorted(set(y_fit) | set(classes_old) | {"none:none"})`, so removed tools'
classes are retained in any future retrain. Category: autotrain logic.

### S-3 — stale lock after killed job
Repro: subprocess `schedule_update(tools_with_gadgets, artifact=temp_head, out=temp_out)` then SIGKILL after 3 s:
`out/autotrain.lock` exists, status `running`; parent's next `schedule_update` returns
`{"scheduled": false, "reason": "already_running"}`. `stale_after` default 3600 s and age is the only check.
Category: autotrain locking. Fix direction: PID liveness (lock stores pid already) before declaring running; shorter
heartbeat/staleness tied to job status; clean on startup.

### S-4 — read-only out dir raises instead of returning status
Repro: chmod 500 `out_dir`; `at.schedule_update(tools, artifact_path=..., out_dir=out_dir)` → `PermissionError(13)`.
The registry hook path (`_semantic_autotrain_hook` → `request_update`) catches it, so the registry response is safe,
but public `schedule_update` docs "never blocks" do not say raises; `_acquire_lock` only catches `FileExistsError`.
Category: autotrain API. Fix: catch OSError in `_acquire_lock`/`schedule_update` and return `{"scheduled": false, "reason": ...}`.

### S-5 — spec text poisoning via braces/arbitrary phrasing (no code execution)
Repro: `synthesize_spec_examples({... phrasing [["add {item} to my {__class__} {x} {zzz}", ...]], nouns specific ["{__class__}","{x}","ok"] ...})` returned 26 rows, 4 containing literal braces in text; no exception; 200-action/500-template spec produced 1600 rows in 9 ms. Any spec phrasing is labelled as that tool's action; a spec that phrases `"add milk to my shopping list"` would train `newtool:create` (old-norm filter only drops exact normalized duplicates). The fixed-pattern regex substitution does not execute formatting. Category: autotrain synthesis/security hardening (cap templates/actions, reject brace/unknown placeholders, label-conflict/OOD checks, gate poisoning).

## Notes / limits of this matrix
- Full retrain end-to-end was not re-run in this matrix (prior agent's e2e + 25-gate suite reported
  `SEMANTIC-AUTOTRAIN-OK`); here I focused on failure/edge paths and used `max_new_classes=0`/corrupt artifact for fast
  job paths.
- Correction-priority case (#10) used a monkeypatched `_corrected_tool`; fallback was not called, but response was
  `abstain` without `_route_state`, so I do not claim it as a clean pass.
- All temp artifacts/registries/out dirs were under `/tmp`; repo artifact/registry hashes are unchanged.
