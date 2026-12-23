#!/usr/bin/env python3
"""crate: bounded delegated tasks in isolated git worktrees.

A *crate* is one bounded unit of delegated work: a goal, the paths it may
touch, the worker command that does it, the checks that must pass, and the
budgets it may not exceed. A *run* is a small set of crates sharing one base
commit, one root outside the checkout, and one concurrency limit. The
orchestrator (this module) creates a linked worktree per crate, starts at most
``max_concurrency`` workers, journals every transition, verifies each
candidate in its own worktree, and finally cherry-picks the passing commits
into a separate integration worktree.

Why a file-tree program instead of an in-process pool: a worker is a whole
agent process that can hang, leak memory or write anywhere it can reach. The
orchestrator has to survive it, so state is on disk (a run can be inspected or
resumed by a later process), each worker is its own process group (a deadline
kills the group, not just the parent), and output is captured through a
bounded reader (a chatty worker cannot grow this process's memory).

The contract is deliberately backend-neutral. ``worker.argv`` is any command
- a shell recipe, a Python worker, ``dsh headless ...``, or a future bridge to
DSH's own subagent tool. Nothing here knows what an agent is; it knows what a
bounded, verifiable, attributable task looks like.

Safety rules, each one a way this can be wrong:

* **Never the main checkout.** The crate root must not be inside any git
  checkout, and every worktree path is checked to be inside the run directory
  before it is created or removed. The orchestrator only ever writes in the
  crate root and in linked worktrees.
* **One crate, one worktree, one branch.** A worker cannot see another
  crate's changes while it runs, so a failed crate cannot poison a passing
  one.
* **Path leases.** Two crates in one run may not claim overlapping paths
  unless the run explicitly allows it: parallel edits to the same file are a
  conflict the orchestrator would otherwise discover after paying for both.
* **Fail closed.** A missing verify command, a path outside the contract, a
  binary or symlink change, a security finding, a dirty worktree after
  verification, or a worker that produced no commit is a veto, never a pass.
* **Bounded.** Concurrency, wall time, file count, diff size, output bytes and
  consecutive failures all have defaults and hard caps; a spec above a cap is
  refused instead of clamped silently.
* **No secrets in the contract.** ``worker.env`` may hold only non-secret
  literals. A secret is passed by name through ``worker.passthrough`` and its
  value is read from the parent environment, never written to disk.
* **Attributable.** Every result records the contract digest, base commit,
  candidate commit, diff digest, worker digest and verification rows.

The implementation is split into cohesive modules and re-exported here:

- :mod:`crate_contract` - vocabulary, limits, spec/contract validation.
- :mod:`crate_io` - filesystem, lock and git primitives.
- :mod:`crate_plan` - planning a run directory from a spec.
- :mod:`crate_runtime` - worker processes, the gate, execution pool.
- :mod:`crate_merge` - integration, run status and cleanup.

Usage (see crate_README.md for a full example)::

    python tool_system/crate.py validate --spec run.json
    python tool_system/crate.py plan --spec run.json --root /var/tmp/crates
    python tool_system/crate.py run --run /var/tmp/crates/runs/<id>
    python tool_system/crate.py status --run /var/tmp/crates/runs/<id>
    python tool_system/crate.py merge --run /var/tmp/crates/runs/<id>
    python tool_system/crate.py cleanup --run /var/tmp/crates/runs/<id>

Exit codes keep the loop's contract: 0 pass, 1 veto, 2 unreadable, 3 budget.
"""
import argparse
import json
import os
import sys

from crate_contract import (
    CHECK_OUTPUT,
    DEFAULTS,
    EXIT_BUDGET,
    EXIT_FOR_STATE,
    EXIT_NAMES,
    EXIT_PASS,
    EXIT_UNREADABLE,
    EXIT_VETO,
    FAILED,
    HARD_CAPS,
    KINDS,
    LIMIT_KEYS,
    MAX_ARGV,
    MAX_CHECKS,
    MAX_DIFF_BYTES,
    MAX_GOAL,
    MAX_SPEC_BYTES,
    MAX_WORKER_RESULT,
    MERGED,
    NEEDS_OWNER,
    PASSED,
    QUEUED,
    RUNNING,
    SCHEMA_VERSION,
    SKIPPED,
    TERMINAL,
    TIMEOUT,
    UNREADABLE,
    VERIFYING,
    VERIFY_TAIL,
    ContractError,
    CrateError,
    _argv_errors,
    _check_errors,
    _ENV_NAME,
    _GLOB_CHARS,
    _lease_errors,
    _match_path,
    _path_pattern_errors,
    _pattern_prefix,
    _patterns_overlap,
    _resolve_limits,
    _SECRET_NAME,
    _SECRET_TEXT,
    _SLUG,
    _timeout_value,
    validate_contract,
    validate_spec,
)
from crate_io import (
    _append_jsonl,
    _canonical,
    _checkout_containing,
    _git,
    _head,
    _host_id,
    _Lock,
    _now,
    _read_json,
    _resolve_commit,
    _slug,
    _tail,
    _within,
    _write_json,
    crate_root,
    digest,
    ensure_root,
)
from crate_plan import _prompt, _run_id, plan
from crate_runtime import (
    HERE,
    _aggregate,
    _base_env,
    _Capture,
    _CHILD_ENV_KEYS,
    _collect_diff,
    _commit_worktree,
    _ensure_worktree,
    _execute,
    _finish,
    _load_tasks,
    _pid_alive,
    _pump,
    _read_status,
    _read_worker_result,
    _redact,
    _run_checks,
    _run_process,
    _set_status,
    _status_path,
    _terminate,
    _verify,
    _worker_env,
    run,
)
from crate_merge import _integration_env, cleanup, merge, status


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _load_spec(path):
    if os.path.getsize(path) > MAX_SPEC_BYTES:
        raise ContractError("spec is larger than %d bytes" % MAX_SPEC_BYTES)
    try:
        return _read_json(path)
    except (OSError, ValueError) as exc:
        raise ContractError("cannot read spec %s: %s" % (path, exc))


def _print(obj):
    print(json.dumps(obj, indent=1, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="crate",
        description="Bounded delegated tasks in isolated git worktrees.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="check a run spec without writing")
    p.add_argument("--spec", required=True)

    p = sub.add_parser("plan", help="write a run directory from a spec")
    p.add_argument("--spec", required=True)
    p.add_argument("--root", default=None)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("run", help="execute the queued crates of a run")
    p.add_argument("--run", required=True)
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--crate", action="append", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("status", help="show one run's crates")
    p.add_argument("--run", required=True)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("merge", help="integrate passing crates")
    p.add_argument("--run", required=True)
    p.add_argument("--partial", action="store_true")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("cleanup", help="remove worktrees by policy")
    p.add_argument("--run", required=True)
    p.add_argument("--remove-failed", action="store_true")
    p.add_argument("--integration", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--delete-refs", action="store_true")
    p.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            errors = validate_spec(_load_spec(args.spec))
            _print({"ok": not errors, "errors": errors})
            return EXIT_PASS if not errors else EXIT_UNREADABLE
        if args.command == "plan":
            summary = plan(_load_spec(args.spec), root=args.root)
            _print(summary)
            return EXIT_PASS
        if args.command == "run":
            summary = run(args.run, max_concurrency=args.max_concurrency,
                          only=args.crate, dry_run=args.dry_run)
            _print(summary)
            return summary.get("exit", EXIT_UNREADABLE)
        if args.command == "status":
            summary = status(args.run)
            _print(summary)
            return summary["exit"]
        if args.command == "merge":
            summary = merge(args.run, partial=args.partial)
            _print(summary)
            return summary.get("exit", EXIT_UNREADABLE)
        if args.command == "cleanup":
            summary = cleanup(args.run, remove_failed=args.remove_failed,
                              integration=args.integration, force=args.force,
                              delete_refs=args.delete_refs)
            _print(summary)
            return summary.get("exit", EXIT_UNREADABLE)
    except ContractError as exc:
        _print({"error": "contract", "message": str(exc)})
        return EXIT_UNREADABLE
    except CrateError as exc:
        _print({"error": "crate", "message": str(exc)})
        return EXIT_UNREADABLE
    return EXIT_UNREADABLE


if __name__ == "__main__":
    sys.exit(main())
