"""crate: the bounded worker runtime.

Process capture and deadlines, worktree/commit/diff, the verification gate,
status records, and the concurrency pool that executes crates.
"""

from core_py.loud import fell_back as _fell_back
import concurrent.futures
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import code_review  # noqa: E402

from crate_contract import (
    CHECK_OUTPUT,
    ContractError,
    CrateError,
    EXIT_BUDGET,
    EXIT_FOR_STATE,
    EXIT_PASS,
    EXIT_UNREADABLE,
    EXIT_VETO,
    FAILED,
    HARD_CAPS,
    MAX_DIFF_BYTES,
    MAX_WORKER_RESULT,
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
    _SECRET_TEXT,
    _match_path,
)
from crate_io import (
    _append_jsonl,
    _git,
    _Lock,
    _head,
    _host_id,
    _now,
    _read_json,
    _tail,
    _within,
    _write_json,
    digest,
)

_CHILD_ENV_KEYS = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TMPDIR", "TEMP",
    "TMP", "LANG", "LANGUAGE", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "XDG_CACHE_HOME", "XDG_RUNTIME_DIR", "DISPLAY", "WAYLAND_DISPLAY",
    "DBUS_SESSION_BUS_ADDRESS", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
    "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX",
)

# --------------------------------------------------------------------------
# bounded worker process
# --------------------------------------------------------------------------
class _Capture:
    """A byte sink that keeps the head and counts everything it dropped."""

    def __init__(self, cap):
        self.cap = cap
        self.data = bytearray()
        self.total = 0
        self.lock = threading.Lock()

    def feed(self, chunk):
        with self.lock:
            self.total += len(chunk)
            room = self.cap - len(self.data)
            if room > 0:
                self.data.extend(chunk[:room])

    def text(self):
        with self.lock:
            return bytes(self.data).decode("utf-8", "replace")

    def truncated(self):
        with self.lock:
            return self.total > len(self.data)


def _pump(stream, capture):
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            capture.feed(chunk)
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _terminate(proc):
    """Kill the worker's whole process group, politely then firmly."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:                            # pragma: no cover - Windows
            proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        return
    try:
        proc.wait(timeout=3)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:                            # pragma: no cover - Windows
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _run_process(argv, cwd, env, timeout, cap, on_spawn=None):
    """Run one bounded child; its exit, seconds and capped output.

    ``start_new_session`` on POSIX makes the child a process-group leader, so
    a deadline kills anything it spawned too. Without that, a worker that
    leaks a grandchild holding stdout keeps this reader waiting long after
    the deadline - the same failure run_suites.py documents.
    """
    started = time.monotonic()
    capture = _Capture(cap)
    try:
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=(os.name == "posix"))
    except OSError as exc:
        return {"exit": 127, "timed_out": False, "signal": None,
                "seconds": round(time.monotonic() - started, 3),
                "output": "%s: %s" % (type(exc).__name__, exc),
                "output_bytes": 0, "output_truncated": False}
    if on_spawn is not None:
        try:
            on_spawn(proc.pid)
        except Exception:                # a status write never kills a worker
            _fell_back()
            pass
    reader = threading.Thread(target=_pump, args=(proc.stdout, capture),
                              daemon=True)
    reader.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:  # pragma: no cover - unkillable
            pass
    reader.join(timeout=5)
    return {
        "exit": 124 if timed_out else proc.returncode,
        "timed_out": timed_out,
        "signal": -proc.returncode if (proc.returncode or 0) < 0 else None,
        "seconds": round(time.monotonic() - started, 3),
        "output": capture.text(),
        "output_bytes": capture.total,
        "output_truncated": capture.truncated(),
    }


def _base_env(extra=None):
    env = {key: os.environ[key] for key in _CHILD_ENV_KEYS if key in os.environ}
    for key, value in os.environ.items():
        if key.startswith("LC_"):
            env[key] = value
    env.update(extra or {})
    return env


def _worker_env(task):
    """The worker's environment: a base, named passthroughs, task overrides.

    Passthrough values are read from the parent at spawn time and are never
    written to the task file or the journal.
    """
    env = _base_env()
    for name in task["worker"].get("passthrough") or []:
        if name in os.environ:
            env[name] = os.environ[name]
    env.update(task["worker"].get("env") or {})
    crate_dir = task["dir"]
    tmp = os.path.join(crate_dir, "tmp")
    data = os.path.join(crate_dir, "data")
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(data, exist_ok=True)
    env.update({
        "CRATE_ID": task["id"],
        "CRATE_RUN": task["run"],
        "CRATE_DIR": crate_dir,
        "CRATE_TASK": os.path.join(crate_dir, "task.json"),
        "CRATE_WORKTREE": task["worktree"],
        "CRATE_BASE": task["base"],
        "CRATE_RESULT": task["result_path"],
        "TMPDIR": tmp,
        "REBAR_DATA_ROOT": data,
    })
    env.setdefault("REBAR_TOTEM", "0")
    return env


# --------------------------------------------------------------------------
# worktree, commit, diff, gate
# --------------------------------------------------------------------------
def _ensure_worktree(task):
    worktree = task["worktree"]
    if not _within(worktree, task["dir"]):
        raise CrateError("worktree %s escapes the crate directory" % worktree)
    if os.path.exists(worktree):
        raise CrateError(
            "worktree already exists: %s (a crashed run is inspected and "
            "cleaned up, never silently reused)" % worktree)
    os.makedirs(os.path.dirname(worktree), exist_ok=True)
    rc, out, err = _git(task["repo"], "worktree", "add", "-b", task["branch"],
                       worktree, task["base"])
    if rc != 0:
        raise CrateError("git worktree add failed: %s"
                         % ((err or out).strip()[:500]))
    head = _head(worktree)
    if head != task["base"]:
        raise CrateError("new worktree is at %s, expected %s"
                         % (head, task["base"]))
    rc, dirty, err = _git(worktree, "status", "--porcelain")
    if rc != 0:
        raise CrateError("cannot read the new worktree: %s" % err.strip())
    if dirty.strip():
        raise CrateError("new worktree is not clean: %s"
                         % dirty.strip().splitlines()[0])


def _commit_worktree(task):
    """Commit whatever the worker left, and refuse an empty deliverable."""
    worktree = task["worktree"]
    rc, dirty, err = _git(worktree, "status", "--porcelain")
    if rc != 0:
        raise CrateError("cannot read worktree status: %s" % err.strip())
    if dirty.strip():
        rc, out, err = _git(worktree, "add", "-A")
        if rc != 0:
            raise CrateError("git add failed: %s" % (err or out).strip())
        message = "\n".join([
            "crate: %s" % task["id"],
            "",
            "Goal: %s" % task["goal"].splitlines()[0][:200],
            "",
            "Crate-Id: %s" % task["id"],
            "Crate-Run: %s" % task["run"],
            "Crate-Base: %s" % task["base"],
            "Crate-Worker: %s %s" % (
                os.path.basename(task["worker"]["argv"][0]),
                digest(task["worker"]["argv"])[:12]),
        ])
        rc, out, err = _git(
            worktree, "-c", "user.name=rebar-crate",
            "-c", "user.email=crate@localhost", "commit", "--no-gpg-sign",
            "-m", message)
        if rc != 0:
            raise CrateError("git commit failed: %s" % (err or out).strip())
    head = _head(worktree)
    if head == task["base"]:
        raise CrateError("the worker produced no commit")
    rc, dirty, err = _git(worktree, "status", "--porcelain")
    if rc != 0 or dirty.strip():
        raise CrateError("worktree is dirty after commit: %s"
                         % (dirty.strip().splitlines()[:1] or [err.strip()]))
    return head


def _collect_diff(task, commit):
    worktree = task["worktree"]
    span = "%s..%s" % (task["base"], commit)
    rc, names, err = _git(worktree, "diff", "--name-only", "-z", span)
    if rc != 0:
        raise CrateError("cannot list the diff: %s" % err.strip())
    files = [p for p in names.split("\0") if p]
    rc, numstat, err = _git(worktree, "diff", "--numstat", span)
    if rc != 0:
        raise CrateError("cannot measure the diff: %s" % err.strip())
    added = removed = 0
    binary = []
    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        plus, minus, path = parts[0], parts[1], parts[2]
        if plus == "-" or minus == "-":
            binary.append(path)
        else:
            added += int(plus)
            removed += int(minus)
    rc, text, err = _git(worktree, "diff", span)
    if rc != 0:
        raise CrateError("cannot read the diff: %s" % err.strip())
    if len(text.encode("utf-8", "replace")) > MAX_DIFF_BYTES:
        raise CrateError("diff is larger than %d bytes" % MAX_DIFF_BYTES)
    modes = {}
    rc, tree, err = _git(worktree, "ls-tree", "-r", commit)
    if rc == 0:
        for line in tree.splitlines():
            meta, _, path = line.partition("\t")
            parts = meta.split()
            if len(parts) >= 1 and path:
                modes[path] = parts[0]
    return {"files": files, "added": added, "removed": removed,
            "binary": binary, "text": text, "digest": digest(text),
            "modes": modes}


def _redact(text):
    kinds = []
    out = str(text or "")
    for name, pattern in _SECRET_TEXT:
        out, hits = pattern.subn("[redacted:%s]" % name, out)
        if hits:
            kinds.append(name)
    return out, kinds


def _read_worker_result(path):
    """The worker's optional, bounded, redacted self-report."""
    if not os.path.exists(path):
        return {"claims": [], "notes": {}, "privacy": {"redacted": []}}
    if os.path.getsize(path) > MAX_WORKER_RESULT:
        raise CrateError("worker result is larger than %d bytes"
                         % MAX_WORKER_RESULT)
    try:
        data = _read_json(path)
    except (OSError, ValueError) as exc:
        raise CrateError("worker result is not JSON: %s" % exc)
    if not isinstance(data, dict):
        raise CrateError("worker result must be a JSON object")
    claims = data.get("claims") or []
    if not isinstance(claims, list) or len(claims) > 20:
        raise CrateError("worker result claims must be a list of at most 20")
    redacted = []
    clean = []
    for claim in claims:
        if not isinstance(claim, dict):
            raise CrateError("each claim must be an object")
        text = claim.get("text")
        if not isinstance(text, str) or not text.strip():
            raise CrateError("each claim needs non-empty text")
        clean_text, kinds = _redact(text)
        evidence, more = _redact(str(claim.get("evidence") or ""))
        redacted += kinds + more
        clean.append({"text": clean_text[:500], "evidence": evidence[:500]})
    notes = data.get("notes")
    notes = notes if isinstance(notes, dict) else {}
    clean_notes = {}
    for key, value in list(notes.items())[:20]:
        value, kinds = _redact(str(value))
        redacted += kinds
        clean_notes[str(key)[:60]] = value[:500]
    return {"claims": clean, "notes": clean_notes,
            "privacy": {"redacted": sorted(set(redacted))}}


def _run_checks(checks, cwd, env, deadline, cap=CHECK_OUTPUT):
    """Run verification commands until they pass or the deadline hits."""
    rows = []
    reasons = []
    for check in checks:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            reasons.append("verification budget hit before %s" % check["name"])
            rows.append({"name": check["name"], "exit": 124,
                         "seconds": 0, "tail": "budget hit", "timed_out": True})
            break
        timeout = min(check.get("timeout_s") or remaining, remaining)
        result = _run_process(check["argv"], cwd=cwd, env=env,
                              timeout=max(1, timeout), cap=cap)
        rows.append({
            "name": check["name"], "exit": result["exit"],
            "seconds": result["seconds"],
            "tail": _tail(result["output"], VERIFY_TAIL),
            "timed_out": result["timed_out"],
            "output_truncated": result["output_truncated"],
        })
        if result["exit"] != 0:
            reasons.append("verify %s exited %d%s"
                           % (check["name"], result["exit"],
                              " (timed out)" if result["timed_out"] else ""))
    return rows, reasons


def _verify(task, commit, diff, env):
    """The gate: paths, budgets, review, commands, determinism, cleanliness."""
    worktree = task["worktree"]
    reasons = []
    checks = {}

    forbidden = [p for p in diff["files"]
                 if any(_match_path(p, pat) for pat in task["forbidden_paths"])]
    outside = [p for p in diff["files"]
               if not any(_match_path(p, pat) for pat in task["allowed_paths"])]
    if forbidden:
        reasons.append("forbidden path changed: %s" % ", ".join(forbidden[:5]))
    if outside:
        reasons.append("path outside the contract: %s" % ", ".join(outside[:5]))
    odd_modes = [p for p in diff["files"]
                 if diff["modes"].get(p) in ("120000", "160000")]
    if odd_modes:
        reasons.append("symlink or submodule changed: %s"
                       % ", ".join(odd_modes[:5]))
    if diff["binary"]:
        reasons.append("binary file changed: %s"
                       % ", ".join(diff["binary"][:5]))
    checks["paths"] = {"changed": len(diff["files"]),
                       "forbidden": forbidden[:5], "outside": outside[:5],
                       "odd_modes": odd_modes[:5]}

    budget = task["budget"]
    if len(diff["files"]) > budget["max_files"]:
        reasons.append("%d files changed, budget is %d"
                       % (len(diff["files"]), budget["max_files"]))
    if diff["added"] + diff["removed"] > budget["max_diff_lines"]:
        reasons.append("%d diff lines, budget is %d"
                       % (diff["added"] + diff["removed"],
                          budget["max_diff_lines"]))
    checks["budget"] = {"files": len(diff["files"]),
                        "lines": diff["added"] + diff["removed"],
                        "max_files": budget["max_files"],
                        "max_diff_lines": budget["max_diff_lines"]}

    try:
        findings = code_review.review_diff_text(
            diff["text"], root=worktree, security_only=True, budget=2.0)
        severe = [f for f in findings
                  if (f.get("severity") or "") in ("critical", "high")]
        if severe:
            reasons.append("security review: %d high/critical finding(s): %s"
                           % (len(severe), ", ".join(
                               sorted({f.get("code") or "?" for f in severe})[:5])))
        checks["review"] = {"findings": len(findings),
                            "severe": len(severe)}
    except Exception as exc:             # a review that cannot run is not a pass
        reasons.append("review failed: %s: %s" % (type(exc).__name__, exc))
        checks["review"] = {"error": str(exc)}

    deadline = time.monotonic() + budget["max_seconds"]
    rows, command_reasons = _run_checks(task["verify"], worktree, env, deadline)
    reasons += command_reasons
    checks["commands"] = rows
    repeats = task.get("verify_repeat") or 1
    if repeats > 1:
        second, more = _run_checks(task["verify"], worktree, env,
                                   time.monotonic() + budget["max_seconds"])
        reasons += more
        first_codes = [(r["name"], r["exit"]) for r in rows]
        second_codes = [(r["name"], r["exit"]) for r in second]
        checks["deterministic"] = first_codes == second_codes
        checks["commands_repeat"] = second
        if not checks["deterministic"]:
            reasons.append("verification is not deterministic across repeats")

    rc, dirty, err = _git(worktree, "status", "--porcelain")
    if rc != 0:
        reasons.append("cannot read worktree after verification: %s"
                       % err.strip())
    elif dirty.strip():
        reasons.append("verification left the worktree dirty: %s"
                       % ", ".join(dirty.strip().splitlines()[:5]))
    checks["clean_after"] = not (dirty or "").strip()

    exit_code = EXIT_PASS if not reasons else EXIT_VETO
    return {
        "schema": SCHEMA_VERSION,
        "crate": task["id"],
        "at": _now(),
        "exit": exit_code,
        "verdict": "pass" if exit_code == EXIT_PASS else "veto",
        "reasons": reasons,
        "checks": checks,
        "digests": {"contract": task["contract_digest"], "base": task["base"],
                    "commit": commit, "diff": diff["digest"]},
    }


# --------------------------------------------------------------------------
# status and result records
# --------------------------------------------------------------------------
def _status_path(task):
    return os.path.join(task["dir"], "status.json")


def _read_status(task):
    path = _status_path(task)
    return _read_json(path) if os.path.exists(path) else None


def _set_status(task, state, pid=None, started=None, reason="", exit_code=None):
    previous = _read_status(task) or {}
    started = started or previous.get("started")
    now = time.time()
    seconds = None
    if started:
        seconds = round(now - started, 3)
    row = {
        "schema": SCHEMA_VERSION, "crate": task["id"], "state": state,
        "exit": exit_code, "pid": pid, "started": started,
        "ended": _now() if state in TERMINAL else None,
        "seconds": seconds, "reason": reason,
    }
    _write_json(_status_path(task), row)
    _append_jsonl(os.path.join(task["run_dir"], "journal.jsonl"), [{
        "schema": SCHEMA_VERSION, "at": _now(), "event": "crate",
        "run": task["run"], "crate": task["id"], "state": state,
        "exit": exit_code, "pid": pid, "seconds": seconds,
        "reason": reason,
    }])
    return row


def _finish(task, state, exit_code, reason, gate=None, commit=None,
            diff=None, worker=None, result_extra=None):
    started = (_read_status(task) or {}).get("started")
    now = time.time()
    seconds = round(now - started, 3) if started else None
    result = {
        "schema": SCHEMA_VERSION,
        "crate": task["id"],
        "run": task["run"],
        "state": state,
        "exit": exit_code,
        "reason": reason,
        "base": task["base"],
        "commit": commit,
        "diffstat": ({"files": len(diff["files"]),
                      "added": diff["added"], "removed": diff["removed"]}
                     if diff else None),
        "changed_files": (diff["files"][:200] if diff else []),
        "gate": (os.path.join(task["dir"], "gate.json") if gate else None),
        "gate_digest": digest(gate) if gate else None,
        "worker": worker or {},
        "provenance": {
            "contract": task["contract_digest"],
            "worker": digest(task["worker"]["argv"]),
            "parent": task["provenance"].get("parent"),
            "agent": task["provenance"].get("agent"),
            "host": _host_id(),
        },
        "started": (time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                  time.gmtime(started)) if started else None),
        "ended": _now(),
        "seconds": seconds,
    }
    result.update(result_extra or {})
    _write_json(os.path.join(task["dir"], "result.json"), result)
    _set_status(task, state, started=started, reason=reason,
                exit_code=exit_code)
    return {"crate": task["id"], "state": state, "exit": exit_code,
            "reason": reason, "seconds": seconds}


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError, ValueError):
        return True
    return True


# --------------------------------------------------------------------------
# execute one crate
# --------------------------------------------------------------------------
def _execute(task, record):
    current = _read_status(task) or {}
    if current.get("state") in TERMINAL:
        return {"crate": task["id"], "state": current["state"],
                "exit": current.get("exit"), "reason": "already terminal",
                "seconds": current.get("seconds")}
    if current.get("state") in (RUNNING, VERIFYING):
        if _pid_alive(current.get("pid")):
            return {"crate": task["id"], "state": current["state"],
                    "exit": EXIT_UNREADABLE,
                    "reason": "worker still running", "seconds": None}
        return _finish(task, UNREADABLE, EXIT_UNREADABLE,
                       "previous worker disappeared; worktree kept for a "
                       "person to inspect")
    started = time.time()
    _set_status(task, RUNNING, started=started)
    try:
        _ensure_worktree(task)
        env = _worker_env(task)

        def on_spawn(pid):
            _set_status(task, RUNNING, pid=pid, started=started)

        proc = _run_process(task["worker"]["argv"], cwd=task["worktree"],
                            env=env, timeout=task["worker"]["timeout_s"],
                            cap=record["limits"]["max_output_bytes"],
                            on_spawn=on_spawn)
        with open(os.path.join(task["dir"], "worker.log"), "w",
                  encoding="utf-8") as handle:
            handle.write(proc["output"])
        worker = {"exit": proc["exit"], "seconds": proc["seconds"],
                  "timed_out": proc["timed_out"],
                  "output_bytes": proc["output_bytes"],
                  "output_truncated": proc["output_truncated"],
                  "log": os.path.join(task["dir"], "worker.log")}
        if proc["timed_out"]:
            return _finish(task, TIMEOUT, EXIT_BUDGET,
                           "worker exceeded %ds" % task["worker"]["timeout_s"],
                           worker=worker)
        if proc["exit"] != 0:
            return _finish(task, FAILED, EXIT_VETO,
                           "worker exited %d: %s" % (
                               proc["exit"],
                               _tail(proc["output"], 300).strip()),
                           worker=worker)
        _set_status(task, VERIFYING, started=started)
        commit = _commit_worktree(task)
        diff = _collect_diff(task, commit)
        gate = _verify(task, commit, diff, env)
        _write_json(os.path.join(task["dir"], "gate.json"), gate)
        with open(os.path.join(task["dir"], "patch.diff"), "w",
                  encoding="utf-8") as handle:
            handle.write(diff["text"])
        try:
            report = _read_worker_result(task["result_path"])
        except CrateError as exc:
            return _finish(task, FAILED, EXIT_VETO, str(exc), gate=gate,
                           commit=commit, diff=diff, worker=worker)
        if gate["exit"] != EXIT_PASS:
            return _finish(task, FAILED, gate["exit"],
                           "; ".join(gate["reasons"])[:500], gate=gate,
                           commit=commit, diff=diff, worker=worker,
                           result_extra={"worker_report": report})
        return _finish(task, PASSED, EXIT_PASS, "verified", gate=gate,
                       commit=commit, diff=diff, worker=worker,
                       result_extra={"worker_report": report})
    except CrateError as exc:
        return _finish(task, UNREADABLE, EXIT_UNREADABLE, str(exc))
    except Exception as exc:             # one crate never kills the run
        return _finish(task, UNREADABLE, EXIT_UNREADABLE,
                       "%s: %s" % (type(exc).__name__, exc))


# --------------------------------------------------------------------------
# run a pool
# --------------------------------------------------------------------------
def _aggregate(exits):
    exits = list(exits)
    if any(e == EXIT_UNREADABLE for e in exits):
        return EXIT_UNREADABLE
    if any(e == EXIT_BUDGET for e in exits):
        return EXIT_BUDGET
    if any(e == EXIT_VETO for e in exits):
        return EXIT_VETO
    return EXIT_PASS


def _load_tasks(run_dir, record):
    tasks = []
    for crate_id in record["crates"]:
        path = os.path.join(run_dir, "crates", crate_id, "task.json")
        tasks.append(_read_json(path))
    return tasks


def run(run_dir, max_concurrency=None, only=None, dry_run=False):
    """Execute every queued crate, bounded by the run's concurrency limit."""
    run_dir = os.path.abspath(run_dir)
    record = _read_json(os.path.join(run_dir, "run.json"))
    limits = record["limits"]
    if max_concurrency is None:
        concurrency = limits["max_concurrency"]
    elif isinstance(max_concurrency, bool) or not isinstance(max_concurrency,
                                                             int) \
            or max_concurrency < 1:
        raise ContractError("max_concurrency must be a positive integer")
    elif max_concurrency > HARD_CAPS["max_concurrency"]:
        raise ContractError("max_concurrency %d exceeds the hard cap %d"
                            % (max_concurrency, HARD_CAPS["max_concurrency"]))
    else:
        concurrency = max_concurrency

    lock = _Lock(os.path.join(run_dir, "run.lock"))
    if not lock.acquire():
        return {"run": record["run"], "exit": EXIT_UNREADABLE,
                "reason": "another process holds the run lock"}
    try:
        tasks = _load_tasks(run_dir, record)
        wanted = set(only or [])
        unknown = wanted - {t["id"] for t in tasks}
        if unknown:
            raise ContractError("unknown crate(s): %s" % ", ".join(sorted(
                unknown)))
        selected = [t for t in tasks if not wanted or t["id"] in wanted]
        if dry_run:
            return {"run": record["run"], "dry_run": True,
                    "concurrency": concurrency,
                    "crates": [{"crate": t["id"],
                                "state": (_read_status(t) or {}).get(
                                    "state", QUEUED),
                                "worker": t["worker"]["argv"][0]}
                               for t in selected]}
        pending = [t for t in selected
                   if (_read_status(t) or {}).get("state") not in TERMINAL]
        outcomes = []
        failures = 0
        stop = False
        running = {}
        with concurrent.futures.ThreadPoolExecutor(
                max_workers=concurrency) as pool:
            while pending or running:
                while pending and len(running) < concurrency and not stop:
                    task = pending.pop(0)
                    running[pool.submit(_execute, task, record)] = task
                if not running:
                    break
                done, _ = concurrent.futures.wait(
                    running,
                    return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    task = running.pop(future)
                    try:
                        outcome = future.result()
                    except Exception as exc:  # a pool thread must not die
                        outcome = _finish(
                            task, UNREADABLE, EXIT_UNREADABLE,
                            "orchestrator error: %s: %s"
                            % (type(exc).__name__, exc))
                    outcomes.append(outcome)
                    if outcome["exit"] == EXIT_PASS:
                        failures = 0
                    else:
                        failures += 1
                    if failures >= limits["max_failures"]:
                        stop = True
                if stop and pending:
                    for task in pending:
                        outcomes.append(_finish(
                            task, SKIPPED, EXIT_VETO,
                            "stopped after %d consecutive failures"
                            % failures))
                    pending = []
        rows = []
        for task in tasks:
            status = _read_status(task) or {}
            rows.append({"crate": task["id"],
                         "state": status.get("state", QUEUED),
                         "exit": status.get("exit"),
                         "seconds": status.get("seconds"),
                         "reason": status.get("reason", "")})
        summary = {
            "run": record["run"],
            "at": _now(),
            "concurrency": concurrency,
            "crates": rows,
            "counts": {state: sum(1 for r in rows if r["state"] == state)
                       for state in sorted({r["state"] for r in rows})},
            "exit": _aggregate(EXIT_FOR_STATE.get(r["state"], EXIT_UNREADABLE)
                               for r in rows),
        }
        _write_json(os.path.join(run_dir, "run_status.json"), summary)
        return summary
    finally:
        lock.release()
