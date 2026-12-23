"""crate: planning a run.

Validate a spec, resolve its base commit, and write the idempotent run
directory: one task, prompt and status per crate.
"""

import os

from crate_contract import (
    ContractError,
    CrateError,
    QUEUED,
    SCHEMA_VERSION,
    _lease_errors,
    _resolve_limits,
    _timeout_value,
    validate_spec,
)
from crate_io import (
    _append_jsonl,
    _host_id,
    _now,
    _read_json,
    _resolve_commit,
    _slug,
    _within,
    _write_json,
    crate_root,
    digest,
    ensure_root,
)

# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------
def _run_id(spec, base):
    key = digest({"base": base,
                  "crates": [digest(c) for c in spec["crates"]]})
    return "%s-%s" % (_slug(spec.get("name") or "run", 40), key[:8])


def _prompt(task):
    lines = [
        "# Crate %s" % task["id"],
        "",
        "Goal: %s" % task["goal"],
        "",
        "You are one worker in a crate run. Work only inside this git",
        "worktree (%s)." % task["worktree"],
        "Base commit: %s" % task["base"],
        "",
        "Allowed paths:",
    ]
    lines += ["- %s" % p for p in task["allowed_paths"]]
    if task["forbidden_paths"]:
        lines += ["", "Forbidden paths:"]
        lines += ["- %s" % p for p in task["forbidden_paths"]]
    lines += [
        "",
        "Rules:",
        "1. Change only files under the allowed paths.",
        "2. Commit your work in this worktree (a clean tree when you exit).",
        "3. Verification runs after you exit: %s" % ", ".join(
            c["name"] for c in task["verify"]),
        "4. Write %s as JSON with optional claims: "
        '{"claims": [{"text": "...", "evidence": "..."}], "notes": {}}'
        % task["result_path"],
        "5. Never touch another worktree, the main checkout, or the network",
        "   unless the task says so.",
        "",
    ]
    return "\n".join(lines)


def plan(spec, root=None, env=None):
    """Validate a run spec and write its run directory; idempotent per spec.

    Planning is the only step that decides the run id, so replanning the same
    spec returns the existing run instead of creating a second one. Worktrees
    are not created here: a plan is readable even when nothing has run.
    """
    errors = validate_spec(spec)
    if errors:
        raise ContractError("; ".join(errors))
    limits = _resolve_limits(spec.get("limits"))
    repo = os.path.abspath(os.path.expanduser(spec["repo"]))
    if not os.path.exists(os.path.join(repo, ".git")):
        raise CrateError("repo %s is not a git checkout" % repo)
    base = _resolve_commit(repo, spec.get("base") or "HEAD")
    root = ensure_root(root if root is not None else crate_root(env))
    if _within(root, repo):
        raise CrateError("crate root %s is inside the repo %s" % (root, repo))
    if _within(repo, root):
        raise CrateError("repo %s is inside the crate root %s" % (repo, root))
    if not spec.get("allow_overlap"):
        leases = _lease_errors(spec["crates"])
        if leases:
            raise ContractError("; ".join(leases))

    run_id = _run_id(spec, base)
    run_dir = os.path.join(root, "runs", run_id)
    run_path = os.path.join(run_dir, "run.json")
    if os.path.exists(run_path):
        record = _read_json(run_path)
        return {"run": run_id, "dir": run_dir, "created": False,
                "repo": record["repo"], "base": record["base"],
                "crates": record["crates"], "limits": record["limits"]}

    tasks = []
    used = set()
    for index, contract in enumerate(spec["crates"]):
        hint = _slug(contract.get("id_hint") or contract.get("kind"), 24)
        crate_id = "crate-%02d-%s" % (index + 1, hint)
        while crate_id in used:
            crate_id += "-" + digest(contract)[:4]
        used.add(crate_id)
        crate_dir = os.path.join(run_dir, "crates", crate_id)
        worker = contract.get("worker") or {}
        budget = contract.get("budget") or {}
        task = {
            "schema": SCHEMA_VERSION,
            "run": run_id,
            "run_dir": run_dir,
            "id": crate_id,
            "dir": crate_dir,
            "kind": contract["kind"],
            "goal": contract["goal"].strip(),
            "repo": repo,
            "base": base,
            "worktree": os.path.join(crate_dir, "worktree"),
            "branch": "crate/%s/%s" % (run_id[:80], crate_id),
            "allowed_paths": list(contract.get("allowed_paths") or []),
            "forbidden_paths": list(contract.get("forbidden_paths") or []),
            "worker": {
                "argv": list(worker["argv"]),
                "timeout_s": _timeout_value(worker.get("timeout_s"),
                                            limits["max_seconds"],
                                            limits["max_seconds"],
                                            "worker.timeout_s"),
                "env": dict(worker.get("env") or {}),
                "passthrough": list(worker.get("passthrough") or []),
            },
            "verify": [dict(check) for check in contract["verify"]],
            "budget": {
                "max_files": budget.get("max_files", limits["max_files"]),
                "max_diff_lines": budget.get("max_diff_lines",
                                             limits["max_diff_lines"]),
                "max_seconds": budget.get("max_seconds",
                                          limits["max_seconds"]),
            },
            "verify_repeat": limits["verify_repeat"],
            "provenance": dict(contract.get("provenance") or {}),
            "contract_digest": digest(contract),
            "result_path": os.path.join(crate_dir, "worker_result.json"),
        }
        tasks.append(task)

    record = {
        "schema": SCHEMA_VERSION,
        "run": run_id,
        "created": _now(),
        "host": _host_id(),
        "repo": repo,
        "base": base,
        "limits": limits,
        "integration_verify": list(spec.get("integration_verify") or []),
        "crates": [task["id"] for task in tasks],
    }
    os.makedirs(run_dir, exist_ok=True)
    for task in tasks:
        os.makedirs(task["dir"], exist_ok=True)
        _write_json(os.path.join(task["dir"], "task.json"), task)
        with open(os.path.join(task["dir"], "prompt.md"), "w",
                  encoding="utf-8") as handle:
            handle.write(_prompt(task))
        _write_json(os.path.join(task["dir"], "status.json"), {
            "schema": SCHEMA_VERSION, "crate": task["id"], "state": QUEUED,
            "exit": None, "pid": None, "started": None, "ended": None,
            "seconds": None, "reason": "",
        })
    _write_json(run_path, record)
    _append_jsonl(os.path.join(run_dir, "journal.jsonl"), [{
        "schema": SCHEMA_VERSION, "at": _now(), "event": "planned",
        "run": run_id, "base": base, "crates": record["crates"],
        "limits": limits,
    }])
    return {"run": run_id, "dir": run_dir, "created": True, "repo": repo,
            "base": base, "crates": record["crates"], "limits": limits}
