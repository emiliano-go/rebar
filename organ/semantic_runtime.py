"""Runtime hooks: autoroute, update requests, locking, scheduling and the CLI."""
from __future__ import annotations
from .semantic_spec import DEFAULT_OUT_DIR, load_tools, mcp_tool_specs, merge_tool_maps, torch_available, update_status
from .semantic_head import _status_path, _write_status
from .semantic_retrain import retrain, rollback
from .paths import SEMANTIC_HEAD as DEFAULT_ARTIFACT
import argparse
import copy
import json
import os
import threading
import time



# ------------------------------------------------- opt-in registry hook
AUTOROUTE_ENV = "REBAR_SEMANTIC_AUTOROUTE"
AUTOTRAIN_DIR_ENV = "REBAR_SEMANTIC_AUTOTRAIN_DIR"


def autoroute_enabled():
    """True only for the explicit opt-in value ``REBAR_SEMANTIC_AUTOROUTE=1``."""
    return os.environ.get(AUTOROUTE_ENV) == "1"


def _hook_paths(out_dir=None):
    """Artifact and output dir for the registry hook, honoring the env."""
    artifact = os.environ.get("REBAR_SEMANTIC_HEAD") or DEFAULT_ARTIFACT
    out = out_dir or os.environ.get(AUTOTRAIN_DIR_ENV) or DEFAULT_OUT_DIR
    return artifact, out


def request_update(tools, out_dir=None, mcp_tools=None, **kw):
    """Opt-in hook: after a registry change, schedule a background retrain.

    Disabled unless ``REBAR_SEMANTIC_AUTOROUTE=1`` (returns ``None`` then).
    Never blocks and never raises: a failure is reported as a schedule dict
    with ``scheduled: False`` so the registry caller's response is untouched.
    """
    if not autoroute_enabled():
        return None
    try:
        artifact, out = _hook_paths(out_dir)
        return schedule_update(tools, artifact_path=artifact, out_dir=out,
                               mcp_tools=mcp_tools, **kw)
    except Exception as exc:
        return {"scheduled": False, "reason": "hook error: %s" % exc}


def maybe_update_on_init(tools, out_dir=None, mcp_tools=None):
    """Opt-in startup catch-up: schedule only when the artifact is stale.

    A process that starts after a tool was registered or removed while it was
    down sees a digest/class mismatch; schedule the same gated job in the
    background. Nothing is imported or called when the flag is off.
    """
    if not autoroute_enabled():
        return None
    try:
        artifact, out = _hook_paths(out_dir)
        st = update_status(tools, artifact, mcp_tools=mcp_tools)
        status = st.get("status")
        if status in ("needs_retrain", "error"):
            res = schedule_update(tools, artifact_path=artifact, out_dir=out,
                                  mcp_tools=mcp_tools)
            return {
                "status": status,
                "scheduled": bool(res.get("scheduled")),
                "reason": res.get("reason"),
                "schedule": res,
                "missing_tools": st.get("missing_tools", []),
                "mcp_missing_tools": st.get("mcp_missing_tools", []),
                "torch_available": res.get("torch_available",
                                           torch_available()),
            }
        return {"status": status, "scheduled": False}
    except Exception as exc:
        return {"status": "error", "scheduled": False, "error": str(exc)}


# ----------------------------------------------------------- background job
_JOBS = {}
_JOBS_LOCK = threading.Lock()
DEFAULT_LOCK_TIMEOUT_S = 3600


def _pid_alive(pid):
    """True when ``pid`` is a live process (or exists and we lack permission)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except Exception:
        return False
    return True


def _lock_owner_pid(lock_path):
    try:
        with open(lock_path, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("pid") is not None:
            return data.get("pid")
    except Exception:
        pass
    return None


def _lock_running(lock_path, stale_after=3600):
    """True when the lock exists and its owner is alive (or cannot be checked)."""
    try:
        st = os.stat(lock_path)
    except FileNotFoundError:
        return False
    except OSError:
        return False
    pid = _lock_owner_pid(lock_path)
    if pid is not None:
        if not _pid_alive(pid):
            return False
        return True
    return (time.time() - st.st_mtime) <= stale_after


def _acquire_lock(lock_path, stale_after=3600):
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    try:
        st = os.stat(lock_path)
        pid = _lock_owner_pid(lock_path)
        stale = (time.time() - st.st_mtime) > stale_after
        if pid is not None and not _pid_alive(pid):
            stale = True
        if stale:
            try:
                os.unlink(lock_path)
            except OSError:
                pass
    except FileNotFoundError:
        pass
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "started_unix": int(time.time())}).encode("utf-8"))
    finally:
        os.close(fd)
    return True


def schedule_update(tools, artifact_path=DEFAULT_ARTIFACT, out_dir=None,
                    gate_config=None, lock_path=None, stale_after=3600,
                    mcp_tools=None):
    """Start a background retrain; return immediately (never blocks serving).

    The lockfile makes concurrent callers no-op: the second caller gets
    {"scheduled": False, "reason": "already_running"}. Status is observable
    in ``status.json`` inside out_dir (also returned as status_path).
    """
    out_dir = out_dir or DEFAULT_OUT_DIR
    lock_path = lock_path or os.path.join(out_dir, "autotrain.lock")
    status_path = _status_path(out_dir)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        return {
            "scheduled": False,
            "reason": "out dir not writable: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }
    try:
        acquired = _acquire_lock(lock_path, stale_after=stale_after)
    except OSError as exc:
        return {
            "scheduled": False,
            "reason": "out dir not writable: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }
    if not acquired:
        return {
            "scheduled": False,
            "reason": "already_running",
            "lock_path": lock_path,
            "status_path": status_path,
        }
    try:
        tools_copy = copy.deepcopy(merge_tool_maps(tools, mcp_tools))
        cfg_copy = copy.deepcopy(gate_config) if gate_config else None
    except Exception as exc:
        try:
            os.unlink(lock_path)
        except OSError:
            pass
        return {
            "scheduled": False,
            "reason": "invalid arguments: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }

    try:
        _write_status(out_dir, {
            "state": "running",
            "artifact": os.path.abspath(artifact_path),
            "out_dir": os.path.abspath(out_dir),
            "started_unix": int(time.time()),
            "scheduled": True,
            "pid": os.getpid(),
            "mcp_tools": sorted(mcp_tool_specs(mcp_tools)) if mcp_tools else [],
            "torch_available": torch_available(),
        })
    except OSError as exc:
        try:
            os.unlink(lock_path)
        except OSError:
            pass
        return {
            "scheduled": False,
            "reason": "out dir not writable: %s" % exc,
            "lock_path": lock_path,
            "status_path": status_path,
        }

    def _work():
        try:
            retrain(tools_copy, artifact_path, out_dir=out_dir, gate_config=cfg_copy)
        except Exception as exc:  # retrain already catches; belt and braces
            try:
                _write_status(out_dir, {"state": "error", "error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                os.unlink(lock_path)
            except OSError:
                pass
            with _JOBS_LOCK:
                _JOBS.pop(os.path.abspath(lock_path), None)

    thread = threading.Thread(target=_work, name="semantic-autotrain", daemon=True)
    with _JOBS_LOCK:
        _JOBS[os.path.abspath(lock_path)] = thread
    thread.start()
    return {
        "scheduled": True,
        "lock_path": lock_path,
        "status_path": status_path,
        "torch_available": torch_available(),
        "thread": thread,
    }


def job_status(out_dir=None, lock_path=None):
    """Current status of an out_dir job: status.json content plus lock state."""
    out_dir = out_dir or DEFAULT_OUT_DIR
    lock_path = lock_path or os.path.join(out_dir, "autotrain.lock")
    out = {"state": "unknown", "running": False, "status_path": _status_path(out_dir)}
    try:
        with open(_status_path(out_dir), encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            out.update(data)
    except Exception:
        pass
    out["running"] = _lock_running(lock_path)
    return out


# ---------------------------------------------------------------------- CLI
def _parse_gate(text):
    if not text:
        return None
    if os.path.exists(text):
        with open(text, encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m organ.semantic_autotrain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_status = sub.add_parser("status")
    p_status.add_argument("--artifact", default=DEFAULT_ARTIFACT)
    p_status.add_argument("--tools", default=None)
    p_retrain = sub.add_parser("retrain")
    p_retrain.add_argument("--artifact", required=True)
    p_retrain.add_argument("--out-dir", default=None)
    p_retrain.add_argument("--tools", default=None)
    p_retrain.add_argument("--gate-config", default=None)
    p_retrain.add_argument("--cache", default=None)
    p_sched = sub.add_parser("schedule")
    p_sched.add_argument("--artifact", required=True)
    p_sched.add_argument("--out-dir", default=None)
    p_sched.add_argument("--tools", default=None)
    p_sched.add_argument("--gate-config", default=None)
    p_rb = sub.add_parser("rollback")
    p_rb.add_argument("--artifact", required=True)
    p_rb.add_argument("--backup", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "status":
        tools = load_tools(args.tools) if args.tools else load_tools()
        print(json.dumps(update_status(tools, artifact_path=args.artifact), indent=2, sort_keys=True))
        return 0

    if args.cmd == "retrain":
        tools = load_tools(args.tools) if args.tools else load_tools()
        gate_cfg = _parse_gate(args.gate_config)
        res = retrain(tools, artifact_path=args.artifact, out_dir=args.out_dir,
                      gate_config=gate_cfg, cache_path=args.cache)
        slim = {k: v for k, v in res.items() if k not in ("gates", "cv")}
        if "gates" in res:
            slim["gates_passed"] = res["gates"].get("passed")
            slim["gate_reasons"] = res["gates"].get("reasons")
            slim["val_candidate"] = res["gates"].get("val", {}).get("candidate")
        print(json.dumps(slim, indent=2, sort_keys=True, default=str))
        return 0 if res.get("status") in ("swapped", "up_to_date") else 1

    if args.cmd == "schedule":
        tools = load_tools(args.tools) if args.tools else load_tools()
        gate_cfg = _parse_gate(args.gate_config)
        res = schedule_update(tools, artifact_path=args.artifact, out_dir=args.out_dir,
                              gate_config=gate_cfg)
        res_slim = {k: v for k, v in res.items() if k != "thread"}
        print(json.dumps(res_slim, indent=2, sort_keys=True))
        return 0 if res.get("scheduled") or res.get("reason") == "already_running" else 1

    if args.cmd == "rollback":
        res = rollback(args.artifact, args.backup)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("swapped") else 1
    return 2
