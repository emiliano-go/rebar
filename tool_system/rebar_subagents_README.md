# rebar_subagents: Rebar-native orchestration of bounded subagent crates

`tool_system/rebar_subagents.py` is the Rebar-facing layer over the
bounded-task orchestrator in `tool_system/crate.py`.  It turns one request
into a small plan of subagent tasks, runs at most `max_concurrency` Rebar
workers in isolated git worktrees, verifies every candidate, and integrates
the passing commits into a separate worktree with provenance.

It is three pieces, each with one job:

| Piece | Job |
|---|---|
| `organ/subagent_plan.py` | deterministic decomposition: request plus target paths (or explicit subtasks) -> bounded, lease-disjoint plan |
| `tool_system/rebar_subagents.py` | map a plan onto the crate contract, run it, collect provenance, return one verified outcome |
| `tool_system/rebar_subagent_worker.py` | one crate's worker: ask a running Rebar over HTTP for a bounded JSON edit, check it against the lease, apply it |

Nothing here loads a model or spawns an LLM.  The worker is a client of an
already-running Rebar service; the orchestrator only starts bounded worker
processes.  There is no `git push` anywhere and the source checkout is never
written to.

## Quick start

The Rebar service must already be running (`tool_system/rebar_api.py`) and
the crate root must live outside any git checkout.

```bash
cat > /var/tmp/subtasks.json <<'JSON'
[
  {"goal": "add a note to the docs", "allowed_paths": ["docs"],
   "verify": [{"name": "docs_ok",
               "argv": ["python3", "-c", "import sys; sys.exit(0)"]}]},
  {"goal": "add a helper to the source", "allowed_paths": ["src"],
   "verify": [{"name": "src_ok",
               "argv": ["python3", "-c", "import sys; sys.exit(0)"]}]}
]
JSON

# 1. plan only: no worktree, no worker, just the run directory
python3 tool_system/rebar_subagents.py plan \
  --repo /path/to/checkout --request "small edits" \
  --subtasks-file /var/tmp/subtasks.json

# 2. run the workers, verify, and integrate the passing commits
python3 tool_system/rebar_subagents.py run \
  --repo /path/to/checkout --request "small edits" \
  --subtasks-file /var/tmp/subtasks.json \
  --endpoint http://127.0.0.1:8791 --merge

# 3. inspect and clean up
python3 tool_system/rebar_subagents.py status --run <run dir>
python3 tool_system/rebar_subagents.py cleanup --run <run dir>
```

Without explicit subtasks, name the paths the work may touch:

```bash
python3 tool_system/rebar_subagents.py run \
  --repo /path/to/checkout \
  --request "document the new flag" --targets docs
```

Targets are grouped by their top-level tree, so `docs/a.md` and `docs/b.md`
become one task and `src/x.py` another; two tasks never share a lease.

## The MCP tool

`rebar_mcp.py` exposes the same layer as the `rebar_subagents` tool.  It is a
tool on Rebar's MCP surface, so a harness that offers Rebar's MCP server to a
turn (DSH does) can call it from a normal turn; a bare chat turn with no MCP
tools cannot.

```
rebar_subagents
  operation           "plan" | "run" | "status" | "merge" | "cleanup"   (default "run")
  request             string   what the subagents should accomplish
  repo                string   absolute path to a git checkout
  targets             [string] paths the work may touch (grouped by tree)
  subtasks            [object] explicit tasks: goal, allowed_paths|paths,
                               kind, verify, budget, forbidden_paths, id_hint
  verify              [object] default checks {name, argv, timeout_s}
  integration_verify  [object] checks re-run after each cherry-pick
  limits              object   crate limits (see Bounds)
  worker              object   {backend: "rebar-http", endpoint, model,
                               api_key_env, timeout_s}
  base                string   git ref (default HEAD)
  root                string   crate root outside any checkout
  merge               boolean  integrate passing crates (default true)
  max_concurrency     integer  1..8
  run                 string   run directory for status/merge/cleanup
  partial, remove_failed, integration, force, delete_refs  booleans
```

There is deliberately no `allow_overlap` argument, and the schema exposes no
arbitrary worker command: `worker.argv` is refused unless the operator sets
`REBAR_SUBAGENT_ALLOW_COMMAND=1`.  The Rebar HTTP worker is the surface's only
backend.

## Python API

```python
import rebar_subagents as rs

worker = rs.rebar_worker("http://127.0.0.1:8791", model="rebar")
outcome = rs.execute("add a note", "/path/to/checkout",
                     targets=["docs"], worker=worker, merge=True)
assert outcome["ok"]
```

| Function | Returns |
|---|---|
| `plan_run(request, repo, targets=None, subtasks=None, limits=None, verify=None, kind="edit", worker=None, base=None, integration_verify=None, root=None)` | `{ok, stage, plan, spec_digest, run}`; raises a plan/crate error for an invalid request |
| `execute(...same..., merge=True, max_concurrency=None)` | the outcome document; a refused plan is returned as `{ok: false, stage: "plan", error}`, never raised |
| `status(run_dir)` / `merge(run_dir, partial=False)` / `cleanup(run_dir, ...)` | the crate summary for an existing run |
| `provenance(run_dir, plan_digest=None, spec_digest=None)` | the attribution document read from disk |
| `rebar_worker(...)` / `command_worker(argv, ...)` | worker specs |
| `ERRORS` | the exception tuple a caller must handle |

## The worker contract

A worker is any argv, as in `crate`.  The shipped Rebar worker reads the task
from crate's environment (`$CRATE_TASK`, `$CRATE_WORKTREE`, `$CRATE_RESULT`)
and sends one non-streaming chat request to
`<endpoint>/v1/chat/completions` with:

- `model` from `--model`, `REBAR_SUBAGENT_MODEL`, `REBAR_API_MODEL`, or `rebar`;
- the API key from the variable named by `--api-key-env` (default
  `REBAR_API_KEY`), passed to the worker by name through `worker.passthrough`
  and never written to disk;
- a per-crate `X-Session-Id` (`rebar-subagent-<crate id>`), so two subagents
  cannot share a pending confirmation or conversation state.

The reply must contain one JSON object (prose or a Markdown fence around it is
tolerated):

```json
{"files": {"relative/path": "complete new content"},
 "delete": ["relative/path"],
 "claims": [{"text": "what was done", "evidence": "path or command"}],
 "notes": {"key": "value"}}
```

The worker validates the whole edit before writing anything: every path is
relative, resolves inside the worktree, is covered by `allowed_paths` and not
by `forbidden_paths`; no symlink is written through; at most `--max-files`
paths and `--max-bytes` of content.  A path outside the lease is a refusal,
not a partial edit.  Then crate commits what was left and re-checks the same
lease from the diff.

The endpoint is taken from `--endpoint`, `REBAR_SUBAGENT_URL`,
`REBAR_API_URL`, `REBAR_BASE_URL`, then `http://127.0.0.1:$REBAR_API_PORT`
(default `8791`).

## Verification

Every crate needs at least one check.  A task that declares none gets the
baseline check (`rebar_subagent_check.py`), which re-reads the crate's own
diff and vetoes: a path outside the lease, a binary or non-UTF-8 file, a
committed conflict marker, invalid JSON, or Python that does not compile.
Task-specific checks run in addition to it.  `integration_verify` runs after
each cherry-pick in the integration worktree; a failure resets that
cherry-pick and marks the crate `needs_owner`/`failed` instead of leaving a
half-integrated tip.

## Bounds

All execution bounds are crate's, and a value above a hard cap is refused,
never clamped:

| Limit | Default | Hard cap |
|---|---|---|
| crates per run | 4 | 16 |
| concurrent workers | 2 | 8 |
| worker seconds | 1800 | 3600 |
| files per crate | 20 | 200 |
| diff lines per crate | 1200 | 20000 |
| captured output | 1 MiB | 4 MiB |
| consecutive failures | 3 | 16 |

Planning adds its own cap: a plan has at most `max_tasks` tasks (default 4,
hard cap 16, and never more than the run's `max_crates`).

## Outcome and provenance

`execute` returns, and writes to `<run dir>/subagent_outcome.json`:

```json
{"schema": 1, "ok": true, "stage": "done", "exit": 0,
 "run": "subagent-1a2b3c4d", "dir": "/.../runs/subagent-1a2b3c4d",
 "repo": "/path/to/checkout", "base": "<sha>",
 "plan": {"schema": 1, "mode": "targets", "tasks": [], "digest": "<sha256>"},
 "plan_digest": "<sha256>", "spec_digest": "<sha256>",
 "counts": {"passed": 2}, "crates": [],
 "merged": {"exit": 0, "tip": "<sha>", "worktree": "/.../integration",
            "merged": [{"crate": "...", "source_commit": "<sha>",
                        "integrated_commit": "<sha>"}],
            "conflicts": [], "rejected": []},
 "provenance": {"digest": "<sha256>", "crates": [
     {"crate": "crate-01-docs", "state": "passed", "base": "<sha>",
      "commit": "<sha>", "contract_digest": "<sha256>",
      "worker_digest": "<sha256>", "gate_digest": "<sha256>",
      "diffstat": {}, "changed_files": [], "claims": []}],
   "integration": {}},
 "seconds": 1.2, "outcome_path": "/.../subagent_outcome.json"}
```

Every digest is SHA-256 over canonical JSON.  The plan digest covers the
decomposition, the spec digest the exact crate contract, and the provenance
digest the whole attribution document.  A reader can check a claim against
the run directory without trusting the process that produced it.

## Tests and demo

```bash
python3 tool_system/rebar_subagents_test.py     # 60 checks, no model, no network
```

The suite covers the planning organ (determinism, grouping, refusals), path
lease refusal, bounded concurrency (measured from worker start/end events),
verification veto, integration rollback (both "first pick rejected" and
"second pick rolled back to the first"), merge and provenance, the real Rebar
HTTP worker against a local fake endpoint (including a lease escape), and the
MCP surface including one stdio round trip.

The end-to-end demo is the suite's `test_rebar_http_worker`: a fake Rebar on
loopback returns a JSON edit, the real worker applies it in a crate
worktree, the baseline verification passes, and the commit integrates.  It is
deterministic and needs no checkpoint.

## Limitations

- **MCP, not HTTP.**  The tool is on the MCP surface, not the HTTP API: a run
  outlives one request and MCP tool calls are already long-running, while the
  HTTP surface is a turn surface with request timeouts.  A caller with only the
  chat endpoint can still drive the Python API or the CLI in-process.
- **No local LLM.**  The worker needs a running Rebar service.  Without one,
  the run fails closed at the worker (no edit, no merge); planning and
  verification still work.
- **No resume.**  A crashed run is inspected and cleaned up, never silently
  reused (crate's rule).
- **No push, no auto-merge into a branch.**  The integration tip is a commit
  in a detached worktree for a later deliberate step.  The source checkout's
  HEAD and working tree are not modified (the run only adds worktrees and
  crate branches to it).
- **The caller names the repository.**  There is no repo allowlist: the
  caller is trusted to name a checkout, and the workers are confined to
  per-crate worktrees with leases and verification.  Deployments that expose
  the MCP tool to an untrusted model should restrict what it can reach at the
  process level.
- **One worker backend on the MCP surface.**  `REBAR_SUBAGENT_ALLOW_COMMAND=1`
  is the operator opt-in for another argv; the Rebar HTTP worker is the only
  backend exposed by default.
- **The worker is one turn.**  It asks Rebar once for a bounded edit; it does
  not iterate with the model.  A task that needs several rounds should be
  split into several crates (the plan is the place for that).
- **Verification is caller-chosen.**  The baseline check is a floor, not a
  test suite; a caller that wants behaviour checked must pass real checks.
