#!/usr/bin/env python3
"""rebar_subagents: Rebar-native orchestration of bounded subagent crates.

Why this exists
---------------
``crate.py`` is a host-side orchestrator: it knows how to create worktrees,
run bounded workers, verify a candidate and cherry-pick a passing commit.  It
is deliberately blind to what a Rebar is, and nothing in Rebar could call it:
there was no organ that decomposed a request, no worker that speaks to a
running Rebar, and no tool on the Rebar surface that exposed the run.

This module is that missing layer, split in two honest halves:

* planning is deterministic and lives in :mod:`organ.subagent_plan` - it
  turns a request (plus target paths or explicit subtasks) into a bounded,
  lease-disjoint task plan;
* execution is :mod:`crate` - it creates one worktree per task, runs at most
  ``max_concurrency`` Rebar workers, gates every candidate and integrates the
  passing commits into a separate worktree.

Nothing here is a second implementation of either half.  The orchestrator
only maps a plan to the crate contract, runs it, and returns one verified
outcome with provenance.

Safety rules, each one a way this can be wrong:

* **No bypass of the leases.**  A subagent run never sets
  ``allow_overlap``; overlapping tasks are refused at plan time by the organ
  and again by the crate contract.
* **No local model.**  The default worker is
  :mod:`rebar_subagent_worker`, an HTTP client of an already-running Rebar
  service.  This process never loads weights or spawns an LLM.
* **No push, no main checkout.**  Integration happens in a detached worktree
  under the crate root; ``merge`` records a tip for a later deliberate step.
  No code path here runs ``git push`` or writes to the source checkout.
* **Bounded.**  Task count, concurrency, wall time, files, diff lines and
  output bytes all come from the crate limits and its hard caps; a request
  above a cap is refused, never clamped.
* **Attributable.**  The outcome carries the plan digest, the spec digest,
  each crate's base/commit/contract/worker/gate digests, its claims, and the
  integration tip.

Usage::

    python tool_system/rebar_subagents.py plan --repo /path/to/checkout \\
        --request "add a note to the docs" --targets docs

    python tool_system/rebar_subagents.py run --repo /path/to/checkout \\
        --request "add a note to the docs" --targets docs --merge

    python tool_system/rebar_subagents.py status --run /var/tmp/.../runs/<id>

The same work is exposed to a harness as the ``rebar_subagents`` MCP tool in
:mod:`rebar_mcp`.  See ``rebar_subagents_README.md`` for the contract.
"""
import argparse
import copy
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _path in (HERE, ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import crate  # noqa: E402
research_plan = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'research_plan')
planner = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'subagent_plan')
subagent_route = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'subagent_route')

SCHEMA_VERSION = 1
TOOL_NAME = "rebar_subagents"
DEFAULT_WORKER = "rebar_subagent_worker.py"
BASELINE_CHECK = "rebar_subagent_check.py"
DEFAULT_RESEARCH_DIR = "rebar-subagents/research"
#: A caller-supplied worker argv is arbitrary code execution, so the MCP
#: surface refuses it unless the operator says otherwise.
ALLOW_COMMAND_ENV = "REBAR_SUBAGENT_ALLOW_COMMAND"
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENDPOINT_ENVS = ("REBAR_SUBAGENT_URL", "REBAR_API_URL", "REBAR_BASE_URL")


class SubagentError(RuntimeError):
    """A subagent request cannot become a bounded, verified run."""


#: What a caller of this module must be ready to handle.  The crate errors are
#: part of the public contract because the run directory is the same object:
#: a missing worktree or a held lock is answered with crate's own error.
ERRORS = (SubagentError, planner.PlanError, crate.CrateError)


# --------------------------------------------------------------------------
# worker specs
# --------------------------------------------------------------------------
def endpoint(value=None):
    """The Rebar HTTP endpoint: argument, then environment, then loopback."""
    if value is not None and str(value).strip():
        return str(value).strip().rstrip("/")
    for name in _ENDPOINT_ENVS:
        found = (os.environ.get(name) or "").strip()
        if found:
            return found.rstrip("/")
    return "http://127.0.0.1:%s" % (os.environ.get("REBAR_API_PORT") or "8791")


def rebar_worker(endpoint_url=None, model=None, api_key_env="REBAR_API_KEY",
                 timeout_s=None, extra_argv=None, mode="edit", rounds=None):
    """The worker spec for one Rebar-backed subagent.

    ``passthrough`` names the API key variable instead of storing it: crate
    copies its value from this process at spawn time, never to disk.
    """
    if not isinstance(api_key_env, str) or not _ENV_NAME.match(api_key_env):
        raise SubagentError("api_key_env must be an env name, got %r"
                            % (api_key_env,))
    argv = [sys.executable, os.path.join(HERE, DEFAULT_WORKER),
            "--endpoint", endpoint(endpoint_url)]
    if model:
        if not isinstance(model, str) or len(model) > 120:
            raise SubagentError("model must be a short string")
        argv += ["--model", model]
    if api_key_env != "REBAR_API_KEY":
        argv += ["--api-key-env", api_key_env]
    if mode and mode != "edit":
        if mode != "research":
            raise SubagentError("unknown worker mode %r" % (mode,))
        argv += ["--mode", "research"]
        if rounds is not None:
            if isinstance(rounds, bool) or not isinstance(rounds, int) \
                    or rounds < 1 or rounds > 3:
                raise SubagentError("research rounds must be 1..3")
            argv += ["--rounds", str(rounds)]
    argv += [str(a) for a in (extra_argv or [])]
    worker = {"argv": argv, "passthrough": [api_key_env]}
    if timeout_s is not None:
        worker["timeout_s"] = timeout_s
    return worker


def command_worker(argv, timeout_s=None, env=None, passthrough=None):
    """A worker spec for an explicit command (tests, operators, other backends).

    This is the escape hatch crate already offers; the MCP surface only
    accepts it when ``REBAR_SUBAGENT_ALLOW_COMMAND=1``.
    """
    if not isinstance(argv, list) or not argv or not all(
            isinstance(v, str) and v for v in argv):
        raise SubagentError("worker argv must be a non-empty list of strings")
    worker = {"argv": list(argv), "env": dict(env or {}),
              "passthrough": list(passthrough or [])}
    if timeout_s is not None:
        worker["timeout_s"] = timeout_s
    return worker


def allow_command():
    """Whether this deployment lets a caller name an arbitrary worker argv."""
    return (os.environ.get(ALLOW_COMMAND_ENV) or "").strip().lower() in (
        "1", "true", "yes", "on")


def _baseline_verify():
    """The default check: a task with no checks still gets the floor.

    It reads the crate's own task and worktree, so it is meaningful for any
    edit: changed paths inside the lease, UTF-8 text, no conflict markers,
    valid JSON, compilable Python.  Task-specific checks are added by the
    caller and run in addition to it.
    """
    return [{"name": "baseline",
             "argv": [sys.executable, os.path.join(HERE, BASELINE_CHECK)]}]


# --------------------------------------------------------------------------
# plan -> crate spec
# --------------------------------------------------------------------------
def _contract(task, worker, plan_digest):
    verify = [dict(check) for check in task.get("verify") or []]
    if not verify:
        verify = _baseline_verify()
    provenance = dict(task.get("provenance") or {})
    provenance.update({"agent": "rebar-subagents",
                       "plan": plan_digest,
                       "task": task.get("id_hint")})
    return {
        "kind": task["kind"],
        "goal": task["goal"],
        "id_hint": task.get("id_hint"),
        "allowed_paths": list(task["allowed_paths"]),
        "forbidden_paths": list(task.get("forbidden_paths") or []),
        "worker": copy.deepcopy(worker),
        "verify": verify,
        "budget": dict(task.get("budget") or {}),
        "provenance": provenance,
    }


def build_spec(plan, repo, worker, base=None, integration_verify=None,
               limits=None, allow_overlap=False):
    """Map one organ plan onto the crate run spec, then validate it.

    ``allow_overlap`` exists only to be refused: a subagent run that lets two
    workers edit one path is a race with a nicer name.
    """
    if allow_overlap:
        raise SubagentError("subagent runs never allow overlapping path "
                            "leases")
    errors = planner.plan_errors(plan)
    if errors:
        raise SubagentError("invalid plan: %s" % "; ".join(errors))
    if not isinstance(repo, str) or not repo.strip():
        raise SubagentError("repo must be a path to a git checkout")
    if not isinstance(worker, dict) or not worker.get("argv"):
        raise SubagentError("a worker spec with argv is required")
    limits = crate._resolve_limits(limits)
    spec = {
        "name": "subagent",
        "repo": os.path.abspath(os.path.expanduser(repo)),
        "base": base or "HEAD",
        "limits": limits,
        "crates": [_contract(task, worker, plan["digest"])
                   for task in plan["tasks"]],
        "integration_verify": [dict(check)
                               for check in (integration_verify or [])],
    }
    problems = crate.validate_spec(spec)
    if problems:
        raise SubagentError("invalid subagent spec: %s"
                            % "; ".join(problems))
    return spec


def plan_run(request, repo, targets=None, subtasks=None, limits=None,
             verify=None, kind="edit", worker=None, base=None,
             integration_verify=None, root=None):
    """Decompose, validate and write a run directory.  No worktree yet."""
    crate_limits = crate._resolve_limits(limits)
    plan = planner.decompose(
        request, targets=targets, subtasks=subtasks,
        limits={"max_tasks": crate_limits["max_crates"]},
        verify=verify, kind=kind)
    worker = worker or rebar_worker()
    spec = build_spec(plan, repo, worker, base=base,
                      integration_verify=integration_verify,
                      limits=crate_limits)
    run = crate.plan(spec, root=root)
    return {"ok": True, "stage": "plan", "plan": plan,
            "spec_digest": crate.digest(spec), "run": run}


# --------------------------------------------------------------------------
# provenance and outcome
# --------------------------------------------------------------------------
def _read(path, fallback=None):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return fallback


def provenance(run_dir, plan_digest=None, spec_digest=None):
    """Everything a reader needs to attribute one run, read from disk.

    Deliberately from the run directory rather than from memory: a merge or a
    cleanup can happen in another process, and the record is the truth.
    """
    run_dir = os.path.abspath(run_dir)
    record = _read(os.path.join(run_dir, "run.json"))
    if not record:
        raise SubagentError("not a crate run directory: %s" % run_dir)
    rows = []
    for crate_id in record.get("crates") or []:
        crate_dir = os.path.join(run_dir, "crates", crate_id)
        task = _read(os.path.join(crate_dir, "task.json"), {}) or {}
        state = _read(os.path.join(crate_dir, "status.json"), {}) or {}
        result = _read(os.path.join(crate_dir, "result.json"), {}) or {}
        worker_prov = result.get("provenance") or {}
        report = result.get("worker_report") or {}
        rows.append({
            "crate": crate_id,
            "kind": task.get("kind"),
            "goal": task.get("goal"),
            "allowed_paths": task.get("allowed_paths") or [],
            "lease": (task.get("allowed_paths") or [None])[0],
            "lane": (task.get("provenance") or {}).get("lane"),
            "query": (task.get("provenance") or {}).get("query"),
            "facet": (task.get("provenance") or {}).get("facet"),
            "worktree": task.get("worktree"),
            "state": state.get("state"),
            "exit": state.get("exit"),
            "reason": state.get("reason", ""),
            "seconds": state.get("seconds"),
            "base": task.get("base"),
            "commit": result.get("commit"),
            "contract_digest": (worker_prov.get("contract")
                                or task.get("contract_digest")),
            "worker_digest": worker_prov.get("worker"),
            "gate_digest": result.get("gate_digest"),
            "diffstat": result.get("diffstat"),
            "changed_files": result.get("changed_files") or [],
            "claims": report.get("claims") or [],
            "notes": report.get("notes") or {},
        })
    integration = _read(os.path.join(run_dir, "integration.json"))
    if integration:
        integration = {key: integration.get(key) for key in
                       ("run", "base", "tip", "worktree", "merged", "conflicts",
                        "rejected", "exit", "seconds", "cached")}
    body = {
        "schema": SCHEMA_VERSION,
        "run": record.get("run"),
        "repo": record.get("repo"),
        "base": record.get("base"),
        "host": record.get("host"),
        "limits": record.get("limits"),
        "plan_digest": plan_digest,
        "spec_digest": spec_digest,
        "crates": rows,
        "integration": integration,
    }
    body["digest"] = crate.digest(body)
    return body


def _error(stage, exc, planned=None):
    return {
        "schema": SCHEMA_VERSION,
        "ok": False,
        "stage": stage,
        "exit": crate.EXIT_UNREADABLE,
        "error": {"kind": type(exc).__name__, "message": str(exc)[:2000]},
        "plan_digest": (planned or {}).get("plan", {}).get("digest"),
        "spec_digest": (planned or {}).get("spec_digest"),
        "run": ((planned or {}).get("run") or {}).get("run"),
        "dir": ((planned or {}).get("run") or {}).get("dir"),
    }


def assess(request, targets=None, context_chars=None, sources=None,
           verify=None):
    """Route one request: no_subagents, single_worker, parallel or research."""
    return subagent_route.assess(request, targets=targets,
                                 context_chars=context_chars, sources=sources,
                                 verify=verify)


def execute(request, repo, targets=None, subtasks=None, limits=None,
            verify=None, kind="edit", worker=None, base=None,
            integration_verify=None, root=None, merge=True,
            max_concurrency=None, write_outcome=True):
    """Plan, run, verify and (optionally) integrate one bounded subagent run.

    Returns the outcome document instead of raising for a refused plan: the
    caller of a tool needs the same structured answer whether the request was
    invalid, the workers failed, or the merge hit a conflict.
    """
    started = time.time()
    assessment = assess(request, targets=targets, verify=verify)
    explicit = subtasks is not None
    if not explicit and not targets:
        return {
            "schema": SCHEMA_VERSION, "ok": False, "stage": "assess",
            "exit": crate.EXIT_UNREADABLE,
            "assessment": assessment,
            "error": {"kind": "NeedsInput", "message":
                      "no targets or subtasks: pass the paths the work may "
                      "touch, explicit subtasks, or use research() when the "
                      "assessment is %r" % assessment["decision"]},
        }
    if not explicit and max_concurrency is None and assessment["decision"] \
            in ("parallel_subagents", "research_lanes"):
        max_concurrency = assessment["suggested"]["max_concurrency"]
    try:
        planned = plan_run(request, repo, targets=targets, subtasks=subtasks,
                           limits=limits, verify=verify, kind=kind,
                           worker=worker, base=base,
                           integration_verify=integration_verify, root=root)
    except (planner.PlanError, crate.ContractError, crate.CrateError,
            SubagentError) as exc:
        return _error("plan", exc)

    run_dir = planned["run"]["dir"]
    try:
        summary = crate.run(run_dir, max_concurrency=max_concurrency)
    except (crate.ContractError, crate.CrateError) as exc:
        outcome = _error("run", exc, planned)
        outcome["plan"] = planned["plan"]
        return outcome

    merged = None
    if merge and summary.get("exit") == crate.EXIT_PASS:
        try:
            merged = crate.merge(run_dir)
        except (crate.CrateError, OSError) as exc:
            merged = {"run": planned["run"]["run"], "exit":
                      crate.EXIT_UNREADABLE, "reason": str(exc),
                      "merged": [], "conflicts": [], "rejected": []}

    prov = provenance(run_dir, plan_digest=planned["plan"]["digest"],
                      spec_digest=planned["spec_digest"])
    run_exit = summary.get("exit", crate.EXIT_UNREADABLE)
    if merged is not None:
        final_exit = merged.get("exit", run_exit)
    else:
        final_exit = run_exit
    ok = final_exit == crate.EXIT_PASS
    if ok:
        stage = "done"
    elif merged is not None:
        stage = "merge"
    else:
        stage = "run"
    outcome = {
        "schema": SCHEMA_VERSION,
        "ok": ok,
        "assessment": assessment,
        "assessment_overridden": explicit,
        "stage": stage,
        "exit": final_exit,
        "error": None,
        "run": planned["run"]["run"],
        "dir": run_dir,
        "repo": prov.get("repo"),
        "base": prov.get("base"),
        "plan": planned["plan"],
        "plan_digest": planned["plan"]["digest"],
        "spec_digest": planned["spec_digest"],
        "counts": {state: sum(1 for row in prov["crates"]
                              if row["state"] == state)
                   for state in sorted({row["state"]
                                        for row in prov["crates"]})},
        "crates": [{"crate": row["crate"], "state": row["state"],
                    "exit": row["exit"], "seconds": row["seconds"],
                    "reason": row["reason"]} for row in prov["crates"]],
        "merged": (None if merged is None else {
            "exit": merged.get("exit"),
            "tip": merged.get("tip"),
            "worktree": merged.get("worktree"),
            "merged": merged.get("merged") or [],
            "conflicts": merged.get("conflicts") or [],
            "rejected": merged.get("rejected") or [],
            "reason": merged.get("reason"),
        }),
        "provenance": prov,
        "seconds": round(time.time() - started, 3),
    }
    if write_outcome:
        path = os.path.join(run_dir, "subagent_outcome.json")
        crate._write_json(path, outcome)
        outcome["outcome_path"] = path
    return outcome


# --------------------------------------------------------------------------
# research mode
# --------------------------------------------------------------------------
def _lane_subtasks(lane_plan, output_dir):
    rows = []
    for lane in lane_plan["lanes"]:
        lease = research_plan.lane_lease(output_dir, lane["id"])
        rows.append({
            "id_hint": lane["id"],
            "kind": "research",
            "goal": lane["query"],
            "allowed_paths": [lease],
            "verify": [{"name": "evidence",
                        "argv": [sys.executable,
                                 os.path.join(HERE, BASELINE_CHECK),
                                 "--evidence"]}],
            "provenance": {"lane": lane["id"], "query": lane["query"],
                           "facet": lane.get("facet") or ""},
        })
    return rows


def _evidence_documents(outcome):
    """Per-lane evidence from the integration worktree, or from a passed crate.

    Only a verified lane is read: the integration worktree holds the merged
    ones, and a crate that passed but was not merged is read from its own
    worktree.  A failed lane is a gap, never a partial document.
    """
    provenance = outcome.get("provenance") or {}
    merged_ids = {row.get("crate") for row in
                  (outcome.get("merged") or {}).get("merged") or []}
    integration = (outcome.get("merged") or {}).get("worktree")
    documents = {}
    errors = {}
    for row in provenance.get("crates") or []:
        lane = row.get("lane")
        if not lane:
            continue
        if integration and row.get("crate") in merged_ids:
            base = integration
        elif row.get("state") == crate.PASSED and row.get("worktree"):
            base = row["worktree"]
        else:
            documents[lane] = None
            errors[lane] = "lane state is %s" % row.get("state")
            continue
        path = os.path.join(base, row.get("lease") or "", "evidence.json")
        raw = _read(path)
        if raw is None:
            documents[lane] = None
            errors[lane] = "evidence file is missing: %s" % path
            continue
        problems = research_plan.validate_evidence(raw)
        if problems:
            documents[lane] = None
            errors[lane] = "; ".join(problems)
            continue
        documents[lane] = research_plan.normalize_evidence(
            raw, lane=lane, query=row.get("query") or "")
    return documents, errors


def research(question, repo, lanes=None, limits=None, worker=None,
             output_dir=DEFAULT_RESEARCH_DIR, root=None, merge=True,
             max_concurrency=None, max_claims=None, rounds=None):
    """Run bounded research lanes and return one aggregated evidence pack.

    The router is consulted when the caller did not name the lanes; explicit
    lanes override it, exactly as explicit subtasks override the router in
    :func:`execute`.  Every lane writes one ``evidence.json`` under its own
    lease, is verified for it, and only verified lanes reach the pack.
    """
    started = time.time()
    assessment = assess(question)
    overridden = lanes is not None
    crate_limits = crate._resolve_limits(limits)
    cap = crate_limits["max_crates"]
    if not overridden:
        wanted = assessment["suggested"]["subtasks"] or 1
        if assessment["decision"] in ("no_subagents", "single_worker"):
            wanted = 1
        cap = max(1, min(cap, wanted))
    try:
        lane_plan = research_plan.research_lanes(question, lanes,
                                                 max_lanes=cap)
        subtasks = _lane_subtasks(lane_plan, output_dir)
        worker = worker or rebar_worker(mode="research", rounds=rounds)
    except (research_plan.LaneError, SubagentError, planner.PlanError) \
            as exc:
        return _error("plan", exc)

    if max_concurrency is None and not overridden:
        max_concurrency = assessment["suggested"]["max_concurrency"] or None
    outcome = execute(question, repo, subtasks=subtasks, limits=crate_limits,
                      worker=worker, root=root, merge=merge,
                      max_concurrency=max_concurrency)
    documents, errors = _evidence_documents(outcome)
    try:
        pack = research_plan.aggregate(
            question, lane_plan["lanes"], documents,
            max_claims=max_claims or research_plan.MAX_CLAIMS)
    except research_plan.LaneError as exc:
        return _error("aggregate", exc, {"plan": {"digest": None},
                                         "spec_digest": None,
                                         "run": {"run": outcome.get("run"),
                                                 "dir": outcome.get("dir")}})
    for gap in pack["gaps"]:
        if gap["lane"] in errors:
            gap["reason"] = errors[gap["lane"]]
    ok = bool(outcome.get("ok")) and not pack["gaps"]
    result = {
        "schema": SCHEMA_VERSION,
        "ok": ok,
        "stage": "done" if ok else (outcome.get("stage") or "run"),
        "exit": outcome.get("exit", crate.EXIT_UNREADABLE),
        "error": outcome.get("error"),
        "question": question,
        "run": outcome.get("run"),
        "dir": outcome.get("dir"),
        "repo": outcome.get("repo"),
        "base": outcome.get("base"),
        "assessment": assessment,
        "assessment_overridden": overridden,
        "lanes": lane_plan,
        "evidence": pack,
        "run_ok": outcome.get("ok"),
        "merged": outcome.get("merged"),
        "provenance": outcome.get("provenance"),
        "seconds": round(time.time() - started, 3),
    }
    result["digest"] = crate.digest(result)
    if outcome.get("dir"):
        crate._write_json(os.path.join(outcome["dir"],
                                       "research_pack.json"), result)
        result["pack_path"] = os.path.join(outcome["dir"],
                                           "research_pack.json")
    return result


# --------------------------------------------------------------------------
# thin wrappers over an existing run
# --------------------------------------------------------------------------
def _existing_run(run_dir):
    """A run directory that a status/merge/cleanup call may act on."""
    path = os.path.abspath(run_dir or "")
    if not os.path.isdir(path) or not os.path.exists(
            os.path.join(path, "run.json")):
        raise SubagentError("not a crate run directory: %r" % (run_dir,))
    return path


def status(run_dir):
    return crate.status(_existing_run(run_dir))


def merge(run_dir, partial=False):
    return crate.merge(_existing_run(run_dir), partial=partial)


def cleanup(run_dir, remove_failed=False, integration=False, force=False,
            delete_refs=False):
    return crate.cleanup(_existing_run(run_dir), remove_failed=remove_failed,
                         integration=integration, force=force,
                         delete_refs=delete_refs)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _load_json_file(path, label):
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as exc:
        raise SubagentError("cannot read %s %s: %s" % (label, path, exc))
    return value


def _limits(value):
    if not value:
        return None
    try:
        return json.loads(value)
    except ValueError as exc:
        raise SubagentError("limits must be JSON: %s" % exc)


def _print(obj):
    print(json.dumps(obj, indent=1, sort_keys=True, default=str))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="rebar_subagents",
        description="Rebar-native orchestration of bounded subagent crates.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--repo", required=True,
                       help="absolute path to a git checkout")
        p.add_argument("--request", default="",
                       help="what the subagents should accomplish")
        p.add_argument("--targets", nargs="*", default=None,
                       help="paths the work may touch (decomposed by tree)")
        p.add_argument("--subtasks-file", default=None,
                       help="JSON list of explicit subtasks")
        p.add_argument("--verify-file", default=None,
                       help="JSON list of default verification checks")
        p.add_argument("--integration-verify-file", default=None,
                       help="JSON list of post-cherry-pick checks")
        p.add_argument("--limits", default=None,
                       help="JSON object of crate limits")
        p.add_argument("--root", default=None, help="crate root directory")
        p.add_argument("--base", default=None, help="git ref (default HEAD)")
        p.add_argument("--endpoint", default=None,
                       help="Rebar HTTP endpoint for the worker")
        p.add_argument("--model", default=None)
        p.add_argument("--api-key-env", default="REBAR_API_KEY")
        p.add_argument("--worker-timeout", type=int, default=None)
        p.add_argument("--worker-argv", default=None,
                       help="JSON worker argv (operator escape hatch)")

    p = sub.add_parser("plan", help="decompose and write a run directory")
    common(p)
    p = sub.add_parser("run", help="execute, verify and optionally integrate")
    common(p)
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--merge", dest="merge", action="store_true",
                   default=True)
    p.add_argument("--no-merge", dest="merge", action="store_false")
    p = sub.add_parser("assess", help="route a request to a subagent shape")
    p.add_argument("--request", required=True)
    p.add_argument("--targets", nargs="*", default=None)
    p.add_argument("--context-chars", type=int, default=None)
    p.add_argument("--sources", type=int, default=None)
    p.add_argument("--verify-file", default=None)

    p = sub.add_parser("research", help="run research lanes and aggregate")
    p.add_argument("--repo", required=True)
    p.add_argument("--question", required=True)
    p.add_argument("--lanes-file", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--limits", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--endpoint", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--api-key-env", default="REBAR_API_KEY")
    p.add_argument("--worker-timeout", type=int, default=None)
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--max-claims", type=int, default=None)
    p.add_argument("--no-merge", dest="merge", action="store_false",
                   default=True)
    p = sub.add_parser("status", help="show one run")
    p.add_argument("--run", required=True)
    p = sub.add_parser("merge", help="integrate passing crates")
    p.add_argument("--run", required=True)
    p.add_argument("--partial", action="store_true")
    p = sub.add_parser("cleanup", help="remove worktrees by policy")
    p.add_argument("--run", required=True)
    p.add_argument("--remove-failed", action="store_true")
    p.add_argument("--integration", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--delete-refs", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "assess":
            _print(assess(args.request, targets=args.targets,
                          context_chars=args.context_chars,
                          sources=args.sources,
                          verify=_load_json_file(args.verify_file, "verify")))
            return 0
        if args.command == "research":
            out = research(
                args.question, args.repo,
                lanes=_load_json_file(args.lanes_file, "lanes"),
                limits=_limits(args.limits),
                worker=rebar_worker(args.endpoint, args.model,
                                    args.api_key_env, args.worker_timeout,
                                    mode="research", rounds=args.rounds),
                output_dir=args.output_dir or DEFAULT_RESEARCH_DIR,
                root=args.root, merge=args.merge,
                max_concurrency=args.max_concurrency,
                max_claims=args.max_claims)
            _print(out)
            return 0 if out.get("ok") else out.get("exit", 2)
        if args.command in ("plan", "run"):
            worker = (command_worker(json.loads(args.worker_argv))
                      if args.worker_argv else
                      rebar_worker(args.endpoint, args.model,
                                   args.api_key_env, args.worker_timeout))
            common_args = dict(
                request=args.request, repo=args.repo, targets=args.targets,
                subtasks=_load_json_file(args.subtasks_file, "subtasks"),
                limits=_limits(args.limits),
                verify=_load_json_file(args.verify_file, "verify"),
                worker=worker, base=args.base,
                integration_verify=_load_json_file(
                    args.integration_verify_file, "integration verify"),
                root=args.root)
            if args.command == "plan":
                out = plan_run(**common_args)
            else:
                out = execute(merge=args.merge,
                              max_concurrency=args.max_concurrency,
                              **common_args)
            _print(out)
            return 0 if out.get("ok") else out.get("exit", 2)
        if args.command == "status":
            out = status(args.run)
        elif args.command == "merge":
            out = merge(args.run, partial=args.partial)
        else:
            out = cleanup(args.run, remove_failed=args.remove_failed,
                          integration=args.integration, force=args.force,
                          delete_refs=args.delete_refs)
        _print(out)
        return out.get("exit", 2)
    except (SubagentError, crate.ContractError, crate.CrateError,
            planner.PlanError) as exc:
        _print({"ok": False, "error": {"kind": type(exc).__name__,
                                       "message": str(exc)}})
        return crate.EXIT_UNREADABLE


if __name__ == "__main__":
    sys.exit(main())
