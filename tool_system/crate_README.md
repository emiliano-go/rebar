# crate: bounded subagent tasks in isolated worktrees

`tool_system/crate.py` is a small orchestrator for delegated work. One
**crate** is one task: a goal, a path lease, a worker command, verification
commands and budgets. One **run** is a set of crates sharing a base commit,
a root outside the checkout and a concurrency limit. The orchestrator creates
one git worktree per crate, runs bounded workers, verifies each candidate and
cherry-picks the passing commits into a separate integration worktree.

It is backend-neutral on purpose: `worker.argv` is any command. That can be a
shell recipe, a Python worker, `dsh headless "..."`, or a future bridge to
DSH's subagent tool. Nothing in this module spawns an unbounded agent: at most
`max_concurrency` workers exist, each in its own process group with a
deadline, an output cap and a hard cap on the whole run.

## Quick start

```bash
# 1. a spec: one crate, one worktree, bounded and verifiable
cat > /var/tmp/run.json <<'JSON'
{
  "name": "docs-pass",
  "repo": "/data/agent-work/wt-rebar-orchestrator",
  "base": "HEAD",
  "limits": {"max_crates": 4, "max_concurrency": 2, "max_seconds": 600},
  "crates": [
    {
      "id_hint": "readme",
      "kind": "edit",
      "goal": "Add a one-line note under the title of crate_README.md",
      "allowed_paths": ["tool_system/crate_README.md"],
      "worker": {"argv": ["python3", "/var/tmp/worker.py"],
                 "timeout_s": 300},
      "verify": [{"name": "compiles",
                  "argv": ["python3", "-m", "py_compile",
                           "tool_system/crate.py"],
                  "timeout_s": 120}],
      "budget": {"max_files": 1, "max_diff_lines": 20}
    }
  ]
}
JSON

# 2. validate and plan (writes a run directory; no worktree yet)
python tool_system/crate.py validate --spec /var/tmp/run.json
python tool_system/crate.py plan --spec /var/tmp/run.json --root /var/tmp/crates
#    plan prints {"run": "docs-pass-<id>", "dir": "/var/tmp/crates/runs/..."}

# 3. run the crates (at most max_concurrency at once)
python tool_system/crate.py run --run /var/tmp/crates/runs/docs-pass-<id>

# 4. inspect, integrate, clean up
python tool_system/crate.py status --run /var/tmp/crates/runs/docs-pass-<id>
python tool_system/crate.py merge  --run /var/tmp/crates/runs/docs-pass-<id>
python tool_system/crate.py cleanup --run /var/tmp/crates/runs/docs-pass-<id>
```

A worker reads its task from the environment and works in `$CRATE_WORKTREE`:

```python
# /var/tmp/worker.py - a deliberately dumb example worker
import json, os

task = json.load(open(os.environ["CRATE_TASK"]))
target = os.path.join(os.environ["CRATE_WORKTREE"],
                      "tool_system", "crate_README.md")
with open(target, "a", encoding="utf-8") as fh:
    fh.write("\n<!-- %s -->\n" % task["goal"])

json.dump({"claims": [{"text": "appended a note",
                       "evidence": "tool_system/crate_README.md"}],
           "notes": {"crate": task["id"]}},
          open(os.environ["CRATE_RESULT"], "w"))
```

The worker may commit its own work; if it does not, the orchestrator commits
whatever it left with a message carrying the crate id, run id, base commit and
worker digest. A worker that leaves no change at all is a veto.

## Contract

Run spec (top level):

| Field | Required | Meaning |
|---|---|---|
| `repo` | yes | Absolute path to a git checkout or worktree. |
| `base` | no | Git ref; default `HEAD`, resolved once at plan time. |
| `name` | no | Slug used in the run id. |
| `limits` | no | Bounded knobs (table below). |
| `allow_overlap` | no | Permit crates whose path leases overlap (default false). |
| `integration_verify` | no | Checks run after each cherry-pick. |
| `crates` | yes | 1..`max_crates` task contracts. |

Task contract:

| Field | Required | Meaning |
|---|---|---|
| `kind` | yes | `research`, `edit`, `experiment` or `verify`. |
| `goal` | yes | What the worker should accomplish (<= 4000 chars). |
| `id_hint` | no | Slug in the crate id. |
| `allowed_paths` | yes | Relative globs/prefixes the diff may touch. |
| `forbidden_paths` | no | Relative globs that win over allowed paths. |
| `worker.argv` | yes | Command run with cwd = the crate worktree. |
| `worker.timeout_s` | no | Wall deadline; capped by `max_seconds`. |
| `worker.env` | no | Non-secret literal values. Secret-shaped names are refused. |
| `worker.passthrough` | no | Env names copied from the parent at spawn, never stored. |
| `verify` | yes | 1..8 checks `{name, argv, timeout_s}`; all must pass. |
| `budget` | no | `max_files`, `max_diff_lines`, `max_seconds`. |
| `provenance` | no | Bounded string fields (`parent`, `agent`, `note`, ...). |

## Bounds

| Limit | Default | Hard cap | Env/override |
|---|---|---|---|
| crates per run | 4 | 16 | spec `limits.max_crates` |
| concurrent workers | 2 | 8 | spec limit or `run --max-concurrency` |
| worker seconds | 1800 | 3600 | `limits.max_seconds`, `worker.timeout_s` |
| files per crate | 20 | 200 | `budget.max_files` |
| diff lines per crate | 1200 | 20000 | `budget.max_diff_lines` |
| captured output | 1 MiB | 4 MiB | `limits.max_output_bytes` |
| consecutive failures | 3 | 16 | `limits.max_failures` |

A value above a hard cap is refused, never clamped. `REBAR_CRATE_ROOT`
chooses the run tree (default `$REBAR_DATA_ROOT/crates`, then
`~/.local/share/rebar/crates`); it must live outside any git checkout.

## States and exits

`queued -> running -> verifying -> passed | failed | timeout | unreadable`,
plus `skipped` (stopped after repeated failure), `needs_owner` (merge
conflict) and `merged`.

Exit codes keep the loop's contract: `0` pass, `1` veto, `2` unreadable,
`3` budget/timeout. A run exits with the worst crate exit.

## Files a run leaves

```
<root>/runs/<run-id>/
  run.json                 base, repo, limits, crate ids
  journal.jsonl            every transition, append-only
  run_status.json          last pool summary
  integration.json         merge record (after `merge`)
  cleanup.json             removal record (after `cleanup`)
  integration/             detached integration worktree (after `merge`)
  crates/<crate-id>/
    task.json              resolved contract (no secret values)
    prompt.md              the task as a prompt for a harness worker
    status.json            current state, pid, exit, seconds
    result.json            commit, diffstat, provenance, gate digest
    gate.json              paths, budgets, review, command rows, digests
    worker.log             capped worker output
    patch.diff             the candidate diff
    worktree/              the crate's linked worktree
```

## Merge policy

`merge` refuses unless every crate passed (or `--partial` was given), creates
a detached integration worktree at the run's base, and cherry-picks passing
commits in crate-id order. On a conflict it aborts, restores the integration
tip, records the conflicted files and marks that crate `needs_owner`; it
never guesses a resolution. If `integration_verify` is configured, each
cherry-pick is re-verified and rolled back on failure. It never touches the
main checkout and never pushes: the integration tip is a commit a person or a
later deliberate step can use.

## Not in this prototype

- Resuming a crashed run (a worktree that already exists is refused, not
  reused).
- DSH's `subagent`/`workflow` tools as a backend: those are harness-side, so
  a DSH-native path needs the parent turn to drive them. `prompt.md` per crate
  is the hand-off artifact for that bridge.
- Per-file locking across runs, network policy, and CPU/memory accounting
  (the process group deadline is the current bound).
- Automatic merging into any user branch or pushing anywhere.
