# Gated background auto-retrain for the semantic routing head

Date: 15/12/2026. Scope: `organ/semantic_autotrain.py` (library + CLI),
`tool_system/semantic_autotrain_test.py` (25 gates). Existing modules
(`organ/semantic_route.py`, `organ/semantic_head.npz`, `train_head.py`,
existing tests) were not modified.

## What it does

When a registry gains a new tool (or a tool gets a new action, or its routing
spec changes), the shipped head fails closed on the class/registry binding and
simply abstains. This module turns that into a bounded, reversible maintenance
job:

1. **Detect** — `registry_digest(tools)` hashes the canonical routing-relevant
   fields of every tool spec (name, actions, description, keywords /
   strong_keywords, nouns, phrasing, fields). `update_status(tools, artifact)`
   returns `up_to_date`, `needs_retrain` or `error`, with `missing_tools`,
   `missing_actions`, `missing_classes`, and the digest comparison.
2. **Synthesize** — `synthesize_spec_examples(tool_spec)` builds deterministic
   labelled examples for every action of a new tool from its phrasing
   templates, canonical action patterns, nouns/keywords/description, plus a
   fixed off-topic negative list. Each template is one `template_family`, so
   retrain can hold whole families out for validation. Only for tools/actions
   the artifact does not cover.
3. **Retrain only the linear head** — existing examples reuse the cached
   256-d features (`research/jepa/pilot/features_v3.npz`, keyed by the ordered
   text hash; validated against the train_head construction: 3,064 train +
   281 polarity negatives + 3,621 augmented + 700 val = 7,666 rows). Only the
   new synthetic texts are embedded live through the frozen decoder. The
   decoder is never retrained. Training mirrors the pilot pipeline (linear
   softmax, Adam full-batch 800 steps, lr 0.05, wd 1e-3, seed 0) with
   class-weighted CE (inverse-count power 0.75; chosen on the test case so the
   old classes keep their accuracy when a new class is added), thresholds
   calibrated on train-only grouped 5-fold CV over template families.
4. **Gate** — a candidate artifact is written to a temp file, validated with
   the runtime's own `_load_head` + checkpoint binding check, and accepted only
   if:
   - val accuracy >= baseline (old artifact on the same frozen 700-row val
     split): all-row top-1 and conditional routed top-1;
   - false-route rate on the 100 val negatives <= 0.05;
   - abstention rate on the 600 positives <= 0.30;
   - held-out synthetic templates for the new classes reach top-1 >= 0.60 and
     recall@3 >= 0.75.
5. **Atomic swap + rollback** — rollback copy first, then `os.replace` of the
   validated temp artifact. On any rejection/error the original artifact is
   left byte-identical. `rollback(artifact_path, backup_path)` restores a
   previous artifact atomically (CLI `rollback`). Status JSON is written under
   `out_dir/status.json` for every run (running / swapped / rejected / error /
   up_to_date).
6. **Background** — `schedule_update(...)` starts a daemon thread and returns
   immediately; an `O_CREAT|O_EXCL` lockfile (`out_dir/autotrain.lock`) makes
   concurrent callers return `{"scheduled": False, "reason": "already_running"}`;
   `job_status(out_dir)` exposes the JSON status and lock state. Stale lock
   takeover after 3600 s by mtime (configurable `stale_after`).

The artifact written has the same meta v3 schema the runtime loads: `W, b, mu,
sd, classes, meta` with `classes/tools/class_digest`, `ckpt_binding`
(sha256 + size), `decision_policy` (`tau`, `margin_tau`), `feature_spec`
(256-d `concat(l2(h[-1]), l2(h.mean(0)))`), `threshold_selection`, `training`,
`created_unix`/`updated_unix`, plus new `registry_digest` and `autotrain`
blocks.

## CLI

```
cd /home/eclipse/Documents/GitHub/rebar
.venv/bin/python -m organ.semantic_autotrain status  --artifact organ/semantic_head.npz
.venv/bin/python -m organ.semantic_autotrain retrain --artifact PATH --out-dir DIR
.venv/bin/python -m organ.semantic_autotrain schedule --artifact PATH --out-dir DIR
.venv/bin/python -m organ.semantic_autotrain rollback --artifact PATH --backup PATH
```

`retrain`/`schedule` take `--artifact` (required; pass a temp copy in tests),
optional `--tools` (registry JSON; defaults to
`tool_system/rebartools/tools_registry.json`), `--gate-config` (JSON string or
file), `--cache` (alternate feature cache). Exit 0 on `swapped`/`up_to_date`.

## Test run (25 gates, all pass)

```
OMP_NUM_THREADS=1 taskset -c 6 .venv/bin/python tool_system/semantic_autotrain_test.py
...
-OK registry_digest stable and detects add/remove/modify
-OK update_status real artifact vs full registry needs_retrain
-OK update_status reports up_to_date when digest and classes match
-OK update_status detects a new tool
-OK update_status detects a missing action on a covered tool
-OK update_status detects a modified spec (digest mismatch)
-OK update_status reports error for an unreadable artifact
-OK synthesize_spec_examples covers every action deterministically
-OK synthesize_spec_examples covers a real registry tool
-OK synthesize_spec_examples rejects specs without name/actions
-OK retrain swaps atomically on passing gates
-OK swapped artifact is a new file
-OK retrained artifact adds the new tool classes
-OK old val gates still pass after retrain
-OK new-tool held-out synthetic templates scored and passed
-OK semantic_route loads the retrained artifact and routes the new tool
-OK update_status is up_to_date after the swap
-OK rollback restores the previous artifact atomically
-OK failing gate rejects and leaves artifact byte-identical
-OK schedule_update returns without blocking the caller
-OK second concurrent schedule_update no-ops via the lockfile
-OK scheduled job finishes and its status is observable
-OK default organ/semantic_head.npz was never modified
-OK default organ/semantic_head.npz unchanged across the whole suite
-OK CLI status prints JSON with a status
SEMANTIC-AUTOTRAIN-OK
```

The test's retrain case adds a synthetic tool `gadgets` (actions
`create`, `query`; phrasing templates + nouns) to a temp copy of the shipped
artifact and a tool map of its 6 covered tools plus `gadgets`. Schedule/failure
cases use small `steps`/`per_action_examples` configs to stay quick.

## Measured cost (single core, CPU only, loaded host)

Default retrain with one new 2-action tool (from
`research/jepa/pilot/exp/autotrain/retrain_run.json`):

| quantity | value |
|---|---|
| wall time | **30.7 s** (`user` CPU 16.5 s, single thread) |
| synthetic rows | 21 total = 18 train + 3 held-out (plus reused 7,666 cached old rows) |
| features embedded live | 21 texts (~0.5 s) |
| model load | ~1 s |
| candidate artifact | 39,612 B (was 35,140 B; +2 classes) |

Val gates on that run (val read once after training; thresholds from train-only
CV):

| metric | baseline (old artifact) | candidate |
|---|---|---|
| all-row top-1 | 0.8100 | **0.8186** |
| conditional routed top-1 | 0.8798 | **0.8887** |
| false-route (100 negatives) | 0.0100 | **0.0000** |
| abstain on positives | 0.2250 | **0.2067** |
| new-tool held-out (n=3) | — | top-1 1.0, recall@3 1.0 |

Retraining with more missing tools scales with the number of synthetic
families; live feature extraction is ~40 texts/s on this host (~25 ms/text),
head training ~5 s for the 7.6k-row fit, CV ~25 s.

## Risks and limits

- **Synthetic labels**: new-tool examples come from the tool's own spec and
  fixed patterns, not from real user requests. They teach the class boundary
  enough for the gate, but they are not a substitute for usage data; an
  adversarial or malformed spec can produce poor examples (bounded count,
  length-validated, held-out layer catches gross failure).
- **Security**: registry specs are untrusted input. They are used only as data
  in fixed templates (no eval/format of arbitrary text, no shell), the example
  count is capped (`max_new_classes`, `per_action_examples`), and every retrain
  is gated and reversible. Still, auto-running training adds CPU cost (~30 s
  single core) and a background thread on tool registration; schedule only
  behind an opt-in env flag and never in the request path.
- **Threshold transfer**: CV thresholds can differ from val (as in the pilot);
  here the candidate carried a CV abstain of 0.23 vs val 0.21 and passed all
  gates. A tool whose spec is very different may be rejected — by design.
- **Cost control**: full live registry (27 tools) currently reports 21 missing
  tools and 9 missing actions across covered tools; retraining all of them in
  one job would synthesize many families and take minutes (background only).
  Use `tools` subsets or accept the background cost.
- **Feature cache**: if `features_v3.npz` is absent or its ordered text hash no
  longer matches the train_head construction, the loader recomputes old
  features (minutes). The gate suite skips when the cache/checkpoint/artifact
  is missing.
- **Legacy artifacts** without `registry_digest` report `needs_retrain` until
  retrained once (the auto artifact carries the digest).
- **Stale lock**: a crashed worker leaves `autotrain.lock`; schedule takes it
  over after `stale_after` seconds (default 3600). Status JSON is the source
  of truth.

## Integration notes

Wiring is deliberately left out of `core_py/fallback.py` and `ToolCtl`.
Suggested opt-in integration when the pilot is accepted:

- In `ToolCtl` registration / tool-add path (or a periodic startup check),
  behind `REBAR_SEMANTIC_AUTOROUTE=1` (default off), call
  `organ.semantic_autotrain.schedule_update(live_tools, artifact_path=
  <semantic_head>, out_dir=<state dir>)` after adding a tool. It returns
  immediately; the request path never waits.
- On request: keep the existing keyword router as the primary/explainable
  route. Only when it abstains, consult `organ.semantic_route.route(text,
  tools=live_tools)` (or `route_many` for batches) — the runtime already
  refuses predictions for tools not in the live registry.
- Do not call retrain synchronously from any request handler; batch/queue a
  single scheduled job so concurrent registrations coalesce via the lockfile.
- Watch the status JSON (`state`, `reasons`, `rollback_path`); an operator can
  roll back with `semantic_autotrain.rollback(artifact, backup)`.

## Numeric summary

- 25/25 gates pass (`SEMANTIC-AUTOTRAIN-OK`), default artifact unchanged.
- Full retrain for a new 2-action tool: **30.7 s wall / 16.5 s CPU**, 21
  synthetic rows (18 train + 3 hold-out), artifact 39,612 B.
- Val after retrain: all-row 0.8186 (baseline 0.8100), conditional 0.8887
  (0.8798), false-route 0.0000 (0.0100), abstain-on-positive 0.2067 (0.2250);
  new-tool held-out top-1 1.0 / recall@3 1.0.
- Rejected candidate leaves the artifact byte-identical; rollback restores the
  previous sha256 atomically.
