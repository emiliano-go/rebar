"""crate: integration, run status and worktree cleanup.

Reads a finished run, cherry-picks passing crates into a separate integration
worktree, and removes worktrees by policy.  Never touches the main checkout.
"""

import os
import time

from crate_contract import (
    CrateError,
    EXIT_FOR_STATE,
    EXIT_PASS,
    EXIT_UNREADABLE,
    EXIT_VETO,
    FAILED,
    MERGED,
    NEEDS_OWNER,
    PASSED,
    QUEUED,
)
from crate_io import (
    _git,
    _head,
    _now,
    _read_json,
    _within,
    _write_json,
    _Lock,
)
from crate_runtime import (
    _aggregate,
    _base_env,
    _load_tasks,
    _read_status,
    _run_checks,
    _set_status,
)

# --------------------------------------------------------------------------
# status, merge, cleanup
# --------------------------------------------------------------------------
def status(run_dir):
    """A machine-readable view of one run, with the aggregate exit."""
    run_dir = os.path.abspath(run_dir)
    record = _read_json(os.path.join(run_dir, "run.json"))
    rows = []
    for task in _load_tasks(run_dir, record):
        current = _read_status(task) or {"state": QUEUED}
        result_path = os.path.join(task["dir"], "result.json")
        result = _read_json(result_path) if os.path.exists(result_path) else {}
        rows.append({
            "crate": task["id"],
            "kind": task["kind"],
            "state": current.get("state", QUEUED),
            "exit": current.get("exit"),
            "seconds": current.get("seconds"),
            "reason": current.get("reason", ""),
            "files": (result.get("diffstat") or {}).get("files"),
            "commit": result.get("commit"),
        })
    states = [row["state"] for row in rows]
    exits = [EXIT_FOR_STATE.get(state, EXIT_UNREADABLE) for state in states]
    return {"run": record["run"], "base": record["base"],
            "crates": rows, "exit": _aggregate(exits),
            "counts": {state: states.count(state)
                       for state in sorted(set(states))}}


def _integration_env(run_dir):
    extra = {"TMPDIR": os.path.join(run_dir, "integration-tmp"),
             "REBAR_DATA_ROOT": os.path.join(run_dir, "integration-data")}
    for path in extra.values():
        os.makedirs(path, exist_ok=True)
    return _base_env(extra)


def merge(run_dir, partial=False):
    """Cherry-pick passing crate commits into a separate integration worktree.

    Never the main checkout and never a push: the output is a detached
    integration tip plus a record a person (or a later step) can inspect.
    """
    run_dir = os.path.abspath(run_dir)
    record = _read_json(os.path.join(run_dir, "run.json"))
    lock = _Lock(os.path.join(run_dir, "run.lock"))
    if not lock.acquire():
        return {"run": record["run"], "exit": EXIT_UNREADABLE,
                "reason": "another process holds the run lock"}
    try:
        existing = os.path.join(run_dir, "integration.json")
        if os.path.exists(existing):
            cached = _read_json(existing)
            cached["cached"] = True
            return cached
        tasks = _load_tasks(run_dir, record)
        rows = []
        for task in tasks:
            current = _read_status(task) or {}
            result_path = os.path.join(task["dir"], "result.json")
            result = _read_json(result_path) if os.path.exists(result_path) \
                else {}
            rows.append((task, current.get("state", QUEUED), result))
        bad = [t["id"] for t, state, _ in rows if state != PASSED]
        if bad and not partial:
            return {"run": record["run"], "exit": EXIT_VETO,
                    "reason": "not every crate passed: %s"
                              % ", ".join(bad[:5]),
                    "merged": [], "conflicts": []}
        chosen = [(t, r) for t, state, r in rows if state == PASSED]
        if not chosen:
            return {"run": record["run"], "exit": EXIT_VETO,
                    "reason": "no passing crate to merge",
                    "merged": [], "conflicts": []}
        integration = os.path.join(run_dir, "integration")
        if os.path.exists(integration):
            raise CrateError("integration worktree exists without "
                             "integration.json: %s" % integration)
        rc, out, err = _git(record["repo"], "worktree", "add", "--detach",
                           integration, record["base"])
        if rc != 0:
            raise CrateError("cannot create the integration worktree: %s"
                             % (err or out).strip())
        tip = record["base"]
        merged = []
        conflicts = []
        rejected = []
        started = time.time()
        for task, result in sorted(chosen, key=lambda pair: pair[0]["id"]):
            commit = result.get("commit")
            if not commit:
                rejected.append({"crate": task["id"],
                                 "reason": "result has no commit"})
                continue
            rc, out, err = _git(
                integration, "-c", "user.name=rebar-crate",
                "-c", "user.email=crate@localhost", "cherry-pick", "-x",
                commit)
            if rc != 0:
                rc_u, unmerged, _ = _git(integration, "diff", "--name-only",
                                        "--diff-filter=U")
                files = [p for p in unmerged.splitlines() if p]
                _git(integration, "cherry-pick", "--abort")
                _git(integration, "reset", "--hard", tip)
                conflicts.append({"crate": task["id"], "commit": commit,
                                  "files": files})
                _set_status(task, NEEDS_OWNER, started=None,
                            reason="merge conflict: %s" % ", ".join(files[:5]),
                            exit_code=EXIT_VETO)
                break
            new_tip = _head(integration)
            checks = record.get("integration_verify") or []
            if checks:
                deadline = time.monotonic() + record["limits"]["max_seconds"]
                rows_out, reasons = _run_checks(
                    checks, integration, _integration_env(run_dir), deadline)
                if reasons:
                    _git(integration, "reset", "--hard", tip)
                    rejected.append({"crate": task["id"], "commit": commit,
                                     "reasons": reasons,
                                     "checks": rows_out})
                    _set_status(task, FAILED, started=None,
                                reason="integration verify: %s"
                                       % "; ".join(reasons)[:300],
                                exit_code=EXIT_VETO)
                    break
            merged.append({"crate": task["id"], "source_commit": commit,
                           "integrated_commit": new_tip})
            tip = new_tip
        summary = {
            "run": record["run"],
            "base": record["base"],
            "tip": tip,
            "worktree": integration,
            "merged": merged,
            "conflicts": conflicts,
            "rejected": rejected,
            "at": _now(),
            "seconds": round(time.time() - started, 3),
            "exit": EXIT_PASS if not conflicts and not rejected else EXIT_VETO,
        }
        _write_json(os.path.join(run_dir, "integration.json"), summary)
        return summary
    finally:
        lock.release()


def cleanup(run_dir, remove_failed=False, integration=False, force=False,
            delete_refs=False):
    """Remove crate worktrees by policy; failed ones stay unless asked.

    A failed crate's worktree is the evidence of why it failed, so it is kept
    by default. Every removal is checked to be inside the run directory first.
    """
    run_dir = os.path.abspath(run_dir)
    record = _read_json(os.path.join(run_dir, "run.json"))
    lock = _Lock(os.path.join(run_dir, "run.lock"))
    if not lock.acquire():
        return {"run": record["run"], "exit": EXIT_UNREADABLE,
                "reason": "another process holds the run lock"}
    try:
        actions = []
        for task in _load_tasks(run_dir, record):
            state = (_read_status(task) or {}).get("state", QUEUED)
            worktree = task["worktree"]
            if not _within(worktree, run_dir):
                actions.append({"crate": task["id"], "action": "refused",
                                "reason": "worktree escapes the run dir"})
                continue
            if state not in (PASSED, MERGED) and not remove_failed:
                actions.append({"crate": task["id"], "action": "kept",
                                "reason": "state %s" % state})
                continue
            if os.path.exists(worktree):
                rc, dirty, _err = _git(worktree, "status", "--porcelain")
                if dirty.strip() and not force:
                    actions.append({"crate": task["id"],
                                    "action": "kept_dirty"})
                    continue
                rc, out, err = _git(record["repo"], "worktree", "remove",
                                   "--force", worktree)
                if rc != 0:
                    rc, out, err = _git(record["repo"], "worktree", "remove",
                                       "--force", "--force", worktree)
                if rc != 0:
                    actions.append({"crate": task["id"],
                                    "action": "remove_failed",
                                    "error": (err or out).strip()[:300]})
                    continue
                actions.append({"crate": task["id"], "action": "removed"})
            if delete_refs:
                rc, out, err = _git(record["repo"], "branch", "-D",
                                   task["branch"])
                actions.append({"crate": task["id"],
                                "action": "ref_deleted" if rc == 0
                                else "ref_kept",
                                "branch": task["branch"]})
        if integration:
            path = os.path.join(run_dir, "integration")
            if _within(path, run_dir) and os.path.exists(path):
                rc, dirty, _ = _git(path, "status", "--porcelain")
                if dirty.strip() and not force:
                    actions.append({"crate": None, "action": "integration_kept"})
                else:
                    rc, out, err = _git(record["repo"], "worktree", "remove",
                                       "--force", path)
                    actions.append({"crate": None,
                                    "action": "integration_removed" if rc == 0
                                    else "integration_remove_failed"})
        summary = {"run": record["run"], "at": _now(), "actions": actions,
                   "exit": EXIT_PASS}
        _write_json(os.path.join(run_dir, "cleanup.json"), summary)
        return summary
    finally:
        lock.release()
