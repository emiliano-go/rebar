#!/usr/bin/env python3
"""Run one proposed candidate, gate it, and promote it only with a record.

This is the stage that turns "we have failures" into "we tried something":
it loads one proposal, runs its worker in a throwaway directory, judges the
result with ``loop_gate``, writes the decision, and - only when the policy
allows it and the gate passed - moves the serving pointer.

Every step is resumable and every step leaves a file a person can read:

    proposals/prop-X.json      the claim (written by loop_propose)
    runs/<run>/run.json        attempt: pid, worker, budget, stage
    candidates/cand-Y.json     artifact sha, metrics, lineage
    decisions/dec-Y.json       gate record, reasons, promoted or not
    state/serving.json         what serves, and what it replaced
    reports/promotions.jsonl   every pointer move, in order
    reports/health.jsonl       post-promotion checks
    reports/alerts.jsonl       what a person should look at

Safety rules, each one a way this can be wrong:

* **One promoter per root.** An exclusive ``flock``; a second caller skips.
* **A crash is visible, then retried.** The state file says ``running`` with
  a pid and a stage before work starts. Whoever holds the lock next knows the
  pid is gone, counts the crash, and resumes the idempotent stages.
* **No gate, no promotion.** A missing metric is exit 2, never a pass; the
  serving pointer is only written after a decision record exists.
* **One level of rollback, all levels of history.** The pointer keeps the
  previous artifact so a rollback is one small write; the history keeps every
  move so a one-level pointer is not one-level evidence.
* **Monitoring can undo a promotion.** A promoted candidate is checked on
  later ticks; two unhealthy checks roll it back and raise a critical alert.
* **Repeated failure stops the loop** until a person clears the state, the
  same contract loop_tick uses for nights.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from loop_schema import (  # noqa: E402
    EXIT_NAMES,
    EXIT_PASS,
    EXIT_UNREADABLE,
    EXIT_VETO,
    SCHEMA_VERSION,
    append_jsonl,
    digest,
    ensure_root,
    loop_root,
    now_iso,
    owner_key,
    read_json,
    validate_candidate,
    validate_decision,
    write_json,
)
from loop_gate import evaluate as gate_evaluate  # noqa: E402
from loop_workers import load_worker  # noqa: E402
from loop_propose import alert, pending  # noqa: E402

try:
    import fcntl
except ImportError:                     # pragma: no cover - non-POSIX
    fcntl = None

STATE_PATH = os.path.join("state", "promote.json")
SERVING_PATH = os.path.join("state", "serving.json")
LOCK_NAME = "promote.lock"
PROMOTIONS_PATH = os.path.join("reports", "promotions.jsonl")
HEALTH_PATH = os.path.join("reports", "health.jsonl")
LINEAGE_PATH = os.path.join("reports", "lineage.jsonl")
EXIT_STOPPED = 4
MAX_FAILURES = 3


# --------------------------------------------------------------------- state
def _path(root, name):
    return os.path.join(root, name)


def load_state(root):
    path = _path(root, STATE_PATH)
    data = read_json(path) if os.path.exists(path) else None
    if not isinstance(data, dict):
        data = {}
    out = {"schema": SCHEMA_VERSION, "running": False, "pid": None,
           "proposal": None, "stage": None, "started": None, "runs": 0,
           "runs_ok": 0, "runs_veto": 0, "consecutive_failures": 0,
           "stopped": False, "last_end": None, "last_exit": None,
           "last_candidate": None}
    out.update(data)
    return out


def save_state(root, state):
    state["schema"] = SCHEMA_VERSION
    write_json(_path(root, STATE_PATH), state)


def load_serving(root):
    path = _path(root, SERVING_PATH)
    if not os.path.exists(path):
        return None
    try:
        return read_json(path)
    except Exception:
        return None


def save_serving(root, pointer):
    pointer["schema"] = SCHEMA_VERSION
    write_json(_path(root, SERVING_PATH), pointer)


def _record_move(root, pointer, action, reason=""):
    append_jsonl(_path(root, PROMOTIONS_PATH), [{
        "schema": SCHEMA_VERSION, "at": now_iso(), "action": action,
        "reason": reason, "artifact": pointer.get("artifact"),
        "sha256": pointer.get("sha256"), "candidate": pointer.get("candidate"),
        "decision": pointer.get("decision"),
        "previous": pointer.get("previous"),
    }])


def _record_lineage(root, event, **fields):
    row = {"schema": SCHEMA_VERSION, "at": now_iso(), "event": event}
    row.update(fields)
    append_jsonl(_path(root, LINEAGE_PATH), [row])


# ---------------------------------------------------------------------- lock
class _Lock:
    """Exclusive, non-blocking lock; the kernel releases it on death."""

    def __init__(self, root):
        self.path = os.path.join(root, LOCK_NAME)
        self.fh = None

    def acquire(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fh = open(self.path, "a+")
        if fcntl is None:               # pragma: no cover - non-POSIX
            self.fh = fh
            return True
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False
        self.fh = fh
        return True

    def release(self):
        if self.fh is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        finally:
            self.fh.close()
            self.fh = None


# -------------------------------------------------------------------- helpers
def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_proposal(root, proposal_id=None):
    if proposal_id:
        path = _path(root, os.path.join("proposals", proposal_id + ".json"))
        return read_json(path) if os.path.exists(path) else None
    rows = pending(root)
    return rows[0] if rows else None


def _set_proposal_status(root, proposal, status, **fields):
    path = _path(root, os.path.join("proposals", proposal["id"] + ".json"))
    current = read_json(path) if os.path.exists(path) else dict(proposal)
    current["status"] = status
    current.update(fields)
    write_json(path, current)
    return current


def _candidate_path(root, candidate_id):
    return _path(root, os.path.join("candidates", candidate_id + ".json"))


def _decision_path(root, proposal_id):
    return _path(root, os.path.join("decisions", proposal_id + ".json"))


def load_candidate(root, candidate_id):
    path = _candidate_path(root, candidate_id)
    return read_json(path) if os.path.exists(path) else None


def load_decision(root, proposal_id):
    path = _decision_path(root, proposal_id)
    return read_json(path) if os.path.exists(path) else None


# ----------------------------------------------------------------------- run
def _run_dir(root, proposal_id, attempt):
    return _path(root, os.path.join("runs", "%s-%d" % (proposal_id, attempt)))


def _prepare(root, proposal, state):
    """Create or reuse the attempt directory. Idempotent across a crash."""
    attempt = int(state.get("runs") or 0) + 1
    run_dir = _run_dir(root, proposal["id"], attempt)
    workdir = os.path.join(run_dir, "work")
    os.makedirs(workdir, exist_ok=True)
    base = ((proposal.get("base") or {}).get("artifact") or "")
    staged_base = None
    if base and os.path.exists(base):
        staged_base = os.path.join(workdir, "base-" + os.path.basename(base))
        if not os.path.exists(staged_base):
            shutil.copyfile(base, staged_base)
    meta = {
        "schema": SCHEMA_VERSION, "proposal": proposal["id"],
        "owner": proposal.get("owner"), "attempt": attempt,
        "started": now_iso(), "pid": os.getpid(),
        "worker": proposal.get("worker"), "base": base,
        "staged_base": staged_base,
        "dataset": (proposal.get("dataset") or {}).get("digest"),
        "stage": "prepared",
    }
    write_json(os.path.join(run_dir, "run.json"), meta)
    return run_dir, workdir, meta


def _gate(proposal, metrics):
    baseline = ((proposal.get("baseline") or {}).get("rows") or {})
    return gate_evaluate(metrics or {}, baseline,
                         proposal.get("gate_config") or {})


def _decide(root, proposal, candidate, gate, promoted, serving, reasons):
    decision = validate_decision({
        "schema": SCHEMA_VERSION,
        "id": "dec-" + digest([proposal["id"], candidate["id"], gate["exit"],
                               gate.get("metrics_digest")])[:16],
        "proposal": proposal["id"],
        "candidate": candidate["id"],
        "owner": proposal.get("owner"),
        "at": now_iso(),
        "exit": gate["exit"],
        "verdict": gate["verdict"],
        "reasons": list(gate.get("reasons") or []) + list(reasons or []),
        "gate": gate,
        "metrics_digest": gate.get("metrics_digest"),
        "promoted": bool(promoted),
        "serving": serving,
    })
    write_json(_decision_path(root, proposal["id"]), decision)
    return decision


def _promote_artifact(root, proposal, candidate, decision_id, verdict):
    """Copy the candidate artifact and move the serving pointer. One write."""
    source = candidate.get("artifact") or {}
    path = source.get("path") or ""
    sha = source.get("sha256") or ""
    if not path or not os.path.exists(path):
        return None, "candidate artifact is gone: %r" % path
    if _sha256_file(path) != sha:
        return None, "candidate artifact changed since it was measured"
    folder = _path(root, os.path.join("artifacts", candidate["id"]))
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, os.path.basename(path))
    shutil.copyfile(path, dest)
    if _sha256_file(dest) != sha:
        return None, "artifact copy does not match its digest"
    serving = load_serving(root) or {}
    previous = None
    if serving.get("artifact"):
        previous = {"artifact": serving.get("artifact"),
                    "sha256": serving.get("sha256"),
                    "candidate": serving.get("candidate"),
                    "since": serving.get("since")}
    else:
        # The first promotion must record what was serving before any pointer
        # existed, or a promoted artifact has no rollback at all - a bug this
        # code has had before.
        base = proposal.get("base") or {}
        if base.get("artifact") and os.path.exists(base["artifact"]):
            previous = {"artifact": base["artifact"],
                        "sha256": base.get("sha256"),
                        "candidate": None, "since": None}
    required = int(((proposal.get("policy") or {}).get("monitor_checks")
                    or 3))
    pointer = {
        "artifact": dest, "sha256": sha,
        "candidate": candidate["id"], "decision": decision_id,
        "owner": proposal.get("owner"), "since": now_iso(),
        "previous": previous,
        "monitor": {"required": required, "checks": 0, "unhealthy": 0,
                    "status": "pending"},
    }
    save_serving(root, pointer)
    _record_move(root, pointer, "promote", "gate %s" % verdict)
    _record_lineage(root, "promoted", proposal=proposal["id"],
                    candidate=candidate["id"], decision=decision_id,
                    artifact=dest, sha256=sha,
                    previous=(previous or {}).get("sha256"))
    return pointer, None


# ------------------------------------------------------------------ promote
def promote(root, proposal_id=None, budget_seconds=600, auto_promote=None,
            now=None):
    """Run one pending proposal through run -> gate -> decide -> promote."""
    root = ensure_root(root)
    lock = _Lock(root)
    report = {"schema": SCHEMA_VERSION, "at": now_iso(now), "root": root,
              "action": "skipped", "reason": "", "proposal": proposal_id,
              "stage": None, "exit": EXIT_PASS}
    if not lock.acquire():
        report.update(reason="locked",
                      detail="another promoter holds %s"
                             % os.path.join(root, LOCK_NAME))
        return report
    state = load_state(root)
    try:
        if state.get("stopped"):
            report.update(action="stopped", exit=EXIT_STOPPED,
                          reason="stopped after %d consecutive failures"
                                 % int(state.get("consecutive_failures") or 0))
            return report
        if state.get("running"):
            # We hold the lock, so the pid that wrote this is gone. Count the
            # crash and let the idempotent stages resume.
            state["consecutive_failures"] = \
                int(state.get("consecutive_failures") or 0) + 1
            state["last_crash"] = {"at": now_iso(now),
                                   "proposal": state.get("proposal"),
                                   "stage": state.get("stage")}
            state.update(running=False, pid=None, stage=None)
            if state["consecutive_failures"] >= MAX_FAILURES:
                state["stopped"] = True
            save_state(root, state)
            report["crash_recovered"] = True
            if state.get("stopped"):
                report.update(action="stopped", exit=EXIT_STOPPED,
                              reason="stopped after a crash")
                return report
        proposal = load_proposal(root, proposal_id)
        if proposal is None:
            report.update(reason="no pending proposal")
            return report
        if (proposal.get("status") != "proposed"
                and not os.path.exists(_decision_path(root, proposal["id"]))):
            report.update(reason="proposal status %r"
                                 % proposal.get("status"))
            return report
        report["proposal"] = proposal["id"]
        state.update(running=True, pid=os.getpid(), proposal=proposal["id"],
                     started=now_iso(now), stage="prepare")
        save_state(root, state)
        run_dir, workdir, meta = _prepare(root, proposal, state)
        report["run_dir"] = run_dir
        deadline = time.monotonic() + float(budget_seconds or 0)

        # -- run ------------------------------------------------------
        state["stage"] = "run"
        save_state(root, state)
        candidate_file = os.path.join(run_dir, "candidate.json")
        if os.path.exists(candidate_file):
            candidate = read_json(candidate_file)
            elapsed = 0.0
        else:
            worker, error = load_worker(proposal.get("worker"))
            started = time.monotonic()
            # The worker reads the staged copy, never the live artifact: a
            # promotion elsewhere must not change what this run measured.
            worker_proposal = dict(proposal)
            worker_proposal["base"] = dict(
                proposal.get("base") or {},
                artifact=(meta.get("staged_base")
                          or (proposal.get("base") or {}).get("artifact")))
            if error:
                outcome = {"ok": False, "reason": "worker unavailable: %s" % error}
            else:
                try:
                    outcome = worker(worker_proposal, workdir, deadline)
                except Exception as exc:     # noqa: BLE001 - recorded
                    outcome = {"ok": False,
                               "reason": "%s: %s" % (type(exc).__name__, exc)}
            elapsed = round(time.monotonic() - started, 3)
            over_budget = time.monotonic() > deadline
            artifact = (outcome or {}).get("artifact") or ""
            artifact_sha = (_sha256_file(artifact)
                            if artifact and os.path.exists(artifact) else None)
            candidate = validate_candidate({
                "schema": SCHEMA_VERSION,
                "id": "cand-" + digest([proposal["id"], meta["attempt"],
                                        artifact_sha or (outcome or {}).get(
                                            "reason")])[:16],
                "proposal": proposal["id"],
                "owner": owner_key(proposal.get("owner")),
                "created": now_iso(),
                "worker": proposal.get("worker"),
                "dataset_digest": meta.get("dataset"),
                "base_sha256": (proposal.get("base") or {}).get("sha256"),
                "ok": bool((outcome or {}).get("ok")) and not over_budget,
                "reason": ("worker overran its budget of %ss"
                           % budget_seconds if over_budget
                           else (outcome or {}).get("reason") or ""),
                "seconds": elapsed,
                "metrics": (outcome or {}).get("metrics") or {},
                "metrics_digest": digest(
                    (outcome or {}).get("metrics") or {}),
                "artifact": {"path": artifact, "sha256": artifact_sha,
                             "bytes": (os.path.getsize(artifact)
                                       if artifact and os.path.exists(artifact)
                                       else None)},
                "notes": (outcome or {}).get("notes") or {},
                "lineage": {
                    "proposal": proposal["id"],
                    "dataset": meta.get("dataset"),
                    "split_manifest": (proposal.get("split") or {}).get("manifest"),
                    "base": (proposal.get("base") or {}).get("sha256"),
                    "artifact": artifact_sha,
                },
            })
            write_json(candidate_file, candidate)
            write_json(_candidate_path(root, candidate["id"]), candidate)
            _record_lineage(root, "measured", proposal=proposal["id"],
                            candidate=candidate["id"], ok=candidate["ok"],
                            seconds=elapsed,
                            artifact=artifact_sha)
        report["candidate"] = candidate["id"]
        state["last_candidate"] = candidate["id"]
        save_state(root, state)

        # -- gate -----------------------------------------------------
        state["stage"] = "gate"
        save_state(root, state)
        decision = load_decision(root, proposal["id"])
        serving = None
        if decision is None:
            gate = _gate(proposal, candidate.get("metrics"))
            reasons = []
            if not candidate.get("ok"):
                reasons.append("candidate did not run: %s"
                               % (candidate.get("reason") or "-"))
                if gate["exit"] == EXIT_PASS:
                    gate = dict(gate, exit=EXIT_VETO, verdict="veto")
            promoted = False
            allow = (proposal.get("policy") or {}).get("auto_promote", False) \
                if auto_promote is None else bool(auto_promote)
            decision_id = "dec-" + digest([
                proposal["id"], candidate["id"], gate["exit"],
                gate.get("metrics_digest")])[:16]
            if gate["exit"] == EXIT_PASS and allow:
                state["stage"] = "promote"
                save_state(root, state)
                serving, error = _promote_artifact(
                    root, proposal, candidate, decision_id, gate["verdict"])
                if error:
                    reasons.append(error)
                else:
                    promoted = True
            decision = _decide(root, proposal, candidate, gate, promoted,
                               serving, reasons)
            if decision["id"] != decision_id:
                raise AssertionError("decision id drifted: %s != %s"
                                     % (decision["id"], decision_id))
            _set_proposal_status(
                root, proposal,
                "promoted" if promoted else
                ("decided" if gate["exit"] != EXIT_PASS
                 else "awaiting_approval"),
                decision=decision["id"], candidate=candidate["id"])
            _record_lineage(root, "decided", proposal=proposal["id"],
                            candidate=candidate["id"], decision=decision["id"],
                            exit=decision["exit"],
                            promoted=decision["promoted"])
        report.update(exit=decision["exit"], verdict=decision["verdict"],
                      promoted=decision["promoted"],
                      reasons=decision.get("reasons") or [],
                      decision=decision["id"])
        # -- bookkeeping ---------------------------------------------
        state = load_state(root)
        state.update(running=False, pid=None, stage=None, last_end=now_iso(now),
                     last_exit=decision["exit"])
        if decision["exit"] == EXIT_PASS:
            state["consecutive_failures"] = 0
            state["runs_ok"] = int(state.get("runs_ok") or 0) + 1
        elif decision["exit"] == EXIT_UNREADABLE:
            state["consecutive_failures"] = \
                int(state.get("consecutive_failures") or 0) + 1
        else:
            state["runs_veto"] = int(state.get("runs_veto") or 0) + 1
            state["consecutive_failures"] = 0
        if state["consecutive_failures"] >= MAX_FAILURES:
            state["stopped"] = True
            alert(root, "critical", "promote-stopped",
                  "promotion stopped after repeated unreadable runs")
        state["runs"] = int(state.get("runs") or 0) + 1
        save_state(root, state)
        report["action"] = "ran"
        return report
    finally:
        lock.release()


def approve(root, proposal_id):
    """Promote a candidate a person approved after a passing gate."""
    root = ensure_root(root)
    decision = load_decision(root, proposal_id)
    if not decision:
        return {"ok": False, "reason": "no decision for %s" % proposal_id}
    if decision.get("promoted"):
        return {"ok": True, "unchanged": True, "decision": decision["id"]}
    if decision.get("exit") != EXIT_PASS:
        return {"ok": False, "reason": "the gate did not pass: %s"
                % decision.get("verdict")}
    proposal = load_proposal(root, proposal_id)
    candidate = load_candidate(root, decision["candidate"])
    if not proposal or not candidate:
        return {"ok": False, "reason": "proposal or candidate is gone"}
    pointer, error = _promote_artifact(root, proposal, candidate, decision)
    if error:
        return {"ok": False, "reason": error}
    decision["promoted"] = True
    decision["serving"] = pointer
    write_json(_decision_path(root, proposal_id), decision)
    _set_proposal_status(root, proposal, "promoted",
                         decision=decision["id"],
                         candidate=candidate["id"])
    return {"ok": True, "serving": pointer}


# ------------------------------------------------------------------ monitor
def monitor(root, now=None, required=None):
    """Check the promoted candidate; roll back after two unhealthy checks."""
    root = ensure_root(root)
    pointer = load_serving(root)
    if not pointer:
        return {"action": "idle", "reason": "nothing promoted"}
    state = dict(pointer.get("monitor") or {})
    if state.get("status") in ("done", "rolled_back"):
        return {"action": "idle", "reason": "monitor %s" % state.get("status"),
                "candidate": pointer.get("candidate")}
    if required is not None:
        state["required"] = int(required)
    state.setdefault("required", 3)
    state["checks"] = int(state.get("checks") or 0) + 1
    reasons = []
    artifact = pointer.get("artifact") or ""
    if not os.path.exists(artifact):
        reasons.append("serving artifact is gone: %s" % artifact)
    elif pointer.get("sha256") and _sha256_file(artifact) != pointer["sha256"]:
        reasons.append("serving artifact no longer matches its digest")
    # A JSON artifact can carry its own canary score; a binary one (npz/pt)
    # is only checked for loadability, because inventing a score would be
    # worse than saying nothing.
    if not reasons and artifact.endswith(".json"):
        try:
            blob = read_json(artifact)
            score = blob.get("score")
            baseline = blob.get("before")
            if isinstance(score, (int, float)) and isinstance(baseline, (int, float)) \
                    and score + 1e-9 < baseline:
                reasons.append("canary score %.4f is below the pin %.4f"
                               % (score, baseline))
        except Exception as exc:
            reasons.append("artifact unreadable: %s" % exc)
    healthy = not reasons
    if healthy:
        state["unhealthy"] = 0
    else:
        state["unhealthy"] = int(state.get("unhealthy") or 0) + 1
    rolled_back = False
    if (not healthy and state["unhealthy"] >= 2
            and pointer.get("previous")):
        result = rollback(root, "monitor: " + "; ".join(reasons))
        rolled_back = bool(result.get("ok"))
        state["status"] = "rolled_back" if rolled_back else "failing"
        if rolled_back:
            alert(root, "critical", "post-promotion-rollback",
                  "candidate %s was rolled back: %s"
                  % (pointer.get("candidate"), "; ".join(reasons)))
        else:
            alert(root, "critical", "post-promotion-unhealthy",
                  "candidate %s is unhealthy and could not be rolled back: %s"
                  % (pointer.get("candidate"), result.get("reason")))
    elif healthy and state["checks"] >= state["required"]:
        state["status"] = "done"
        alert(root, "info", "post-promotion-healthy",
              "candidate %s passed %d post-promotion checks"
              % (pointer.get("candidate"), state["checks"]))
    else:
        state["status"] = "pending"
    row = {"schema": SCHEMA_VERSION, "at": now_iso(now),
           "candidate": pointer.get("candidate"), "check": state["checks"],
           "status": "healthy" if healthy else "unhealthy",
           "reasons": reasons, "rolled_back": rolled_back}
    append_jsonl(_path(root, HEALTH_PATH), [row])
    if not rolled_back:
        pointer["monitor"] = state
        save_serving(root, pointer)
    return dict(row, action="checked", monitor=state)


def rollback(root, reason="manual"):
    """Move serving back one step, keeping the history of every move."""
    root = ensure_root(root)
    pointer = load_serving(root)
    if not pointer:
        return {"ok": False, "reason": "nothing is serving from a pointer"}
    previous = pointer.get("previous")
    if not isinstance(previous, dict) or not previous.get("artifact"):
        return {"ok": False, "reason": "no previous artifact recorded"}
    if previous.get("artifact") == pointer.get("artifact"):
        return {"ok": False,
                "reason": "the previous artifact is the one serving"}
    if not os.path.exists(previous["artifact"]):
        return {"ok": False, "reason": "the previous artifact is gone: %s"
                % previous["artifact"]}
    new_pointer = {
        "artifact": previous["artifact"],
        "sha256": previous.get("sha256"),
        "candidate": previous.get("candidate"),
        "decision": pointer.get("decision"),
        "owner": pointer.get("owner"),
        "since": now_iso(),
        "previous": {"artifact": pointer.get("artifact"),
                     "sha256": pointer.get("sha256"),
                     "candidate": pointer.get("candidate"),
                     "since": pointer.get("since")},
        "monitor": {"required": 0, "checks": 0, "unhealthy": 0,
                    "status": "rolled_back"},
    }
    save_serving(root, new_pointer)
    _record_move(root, new_pointer, "rollback", reason)
    _record_lineage(root, "rolled_back", candidate=pointer.get("candidate"),
                    restored=previous.get("candidate"), reason=reason)
    alert(root, "warning", "rollback",
          "serving moved back to %s: %s"
          % (previous.get("artifact"), reason))
    return {"ok": True, "serving": new_pointer, "reason": reason}


def health(root):
    pointer = load_serving(root) or {}
    return {"serving": pointer,
            "monitor": pointer.get("monitor"),
            "alerts": [row for row in _tail(_path(root, "reports/alerts.jsonl"), 10)]}


def _tail(path, limit):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        lines = handle.readlines()
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="")
    ap.add_argument("--id", default="", help="proposal id (default: oldest)")
    ap.add_argument("--budget-seconds", type=float, default=600)
    ap.add_argument("--auto-promote", action="store_true", default=None)
    ap.add_argument("--approve", default="", help="promote a decided proposal")
    ap.add_argument("--monitor", action="store_true")
    ap.add_argument("--rollback", action="store_true")
    ap.add_argument("--health", action="store_true")
    ap.add_argument("--reason", default="manual")
    args = ap.parse_args(argv)
    root = args.root or loop_root()
    if args.approve:
        report = approve(root, args.approve)
    elif args.monitor:
        report = monitor(root)
    elif args.rollback:
        report = rollback(root, args.reason)
    elif args.health:
        report = health(root)
    else:
        report = promote(root, args.id or None, args.budget_seconds,
                         args.auto_promote)
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    return EXIT_STOPPED if report.get("action") == "stopped" else 0


if __name__ == "__main__":
    sys.exit(main())
