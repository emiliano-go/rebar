"""Read-only host inspection: fixed argv, no user text as an argument.

git status/diff/log, --help/man, ps/df, a localhost port check and a PATH
lookup are inspections, not a shell: each command is a constant list, and the
only user words that reach one are a validated command name.
"""

import os
import re
import shutil
import socket
import subprocess

from core_py.safe_bash.policy import SAFE_NAME as _SAFE_NAME
from core_py.safe_bash.render import _abstain, _done
from core_py.safe_bash.workspace import (_engine, _kind, _outside, _q,
                                        _rel_target, _walk)


def _run_argv(argv, cwd=None, timeout=5):
    try:
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True,
                              timeout=timeout, check=False)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)



def _port_answer(port):
    used = False
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        used = sock.connect_ex(("127.0.0.1", port)) == 0
    finally:
        sock.close()
    text = ("Port %d is in use on localhost." % port if used
            else "Port %d is free on localhost." % port)
    return {"status": "done", "tool": "bash", "action": "inspect",
            "command": "port %d" % port, "stdout": text, "stderr": "",
            "exit_code": 0, "reply": text,
            "result": {"port": port, "in_use": used},
            "provenance": {"source": "safe_bash", "tier": "read",
                           "operation": "socket connect to localhost"}}


def _which_answer(ctl, name):
    if not _SAFE_NAME.match(name):
        return _abstain("bad_argument", "not a command name",
                        "Give me one plain command name.")
    found = shutil.which(name)
    text = ("%s is at %s." % (name, found) if found
            else "%s is not on the PATH." % name)
    return {"status": "done", "tool": "bash", "action": "inspect",
            "command": "which %s" % name, "stdout": text, "stderr": "",
            "exit_code": 0 if found else 1, "reply": text,
            "result": {"command": name, "path": found},
            "provenance": {"source": "safe_bash", "tier": "read",
                           "operation": "PATH lookup"}}


def _du_answer(ctl, root, target):
    rel = _rel_target(root, target)
    if rel is None:
        return _outside()
    with _engine(ctl, root) as engine:
        kind = _kind(engine, rel)
        if kind is None:
            return _abstain("not_found", "nothing at that path",
                            "Check the path, or ask me to list the workspace.")
        if kind == "file":
            res = engine.run("stat " + _q(rel))
            size = int((res.get("effects") or [{}])[0].get("size") or 0)
            total, files = size, 1
        else:
            entries = _walk(engine, rel)
            files = [e for e in entries if e[1] == "file"]
            total = sum(e[2] for e in files)
    text = "%d bytes in %d files." % (total, len(files))
    return {"status": "done", "tool": "bash", "action": "inspect",
            "command": "du " + rel, "stdout": text, "stderr": "",
            "exit_code": 0, "reply": text,
            "result": {"total_bytes": total, "files": len(files)},
            "provenance": {"source": "safe_bash", "tier": "read",
                           "root": root, "operation": "sum of file sizes"}}


def _df_answer(ctl):
    code, out, err = _run_argv(["df", "-h"])
    if code != 0 or not out.strip():
        return _abstain("host_command_failed", err.strip() or "df failed",
                        "Ask about one folder instead and I will sum its size.")
    return _host_done("df -h", out, {"tier": "read"})


def _large_files(ctl, root, target):
    rel = _rel_target(root, target)
    if rel is None:
        return _outside()
    with _engine(ctl, root) as engine:
        kind = _kind(engine, rel)
        if kind is None:
            return _abstain("not_found", "nothing at that path",
                            "Check the path, or ask me to list the workspace.")
        if kind == "file":
            rows = [(rel, "file", int((engine.run("stat " + _q(rel))
                                       .get("effects") or [{}])[0].get("size")
                                       or 0))]
        else:
            rows = [e for e in _walk(engine, rel) if e[1] == "file"]
    rows = sorted(rows, key=lambda e: e[2], reverse=True)[:10]
    if not rows:
        text = "No files under that path."
        return _done(ctl, root, "find-large " + rel, text)
    text = "\n".join("%s  %d bytes" % (path, size)
                     for path, _kind, size in rows)
    return _done(ctl, root, "find-large " + rel, text,
                 extra={"files": [{"path": path, "size": size}
                                  for path, _kind, size in rows]},
                 provenance={"source": "safe_bash", "tier": "read",
                             "root": root,
                             "operation": "recursive list + stat, sorted"})


def _git_answer(ctl, root, sub, rest):
    argv = {"status": ["git", "-C", root, "status", "--porcelain=v1"],
            "log": ["git", "-C", root, "log", "--oneline", "-10", "--no-color"],
            "diff": ["git", "-C", root, "diff", "--no-color"]}[sub]
    code, out, err = _run_argv(argv, timeout=10)
    if code != 0:
        return _abstain("not_a_repository", err.strip() or "git failed",
                        "Name a folder inside a git checkout, or ask me to "
                        "list the files instead.")
    text = out.strip() or ("working tree clean" if sub == "status"
                           else "no output")
    return _host_done("git " + sub, text, {"tier": "read", "root": root})


def _help_answer(ctl, name):
    name = name.strip().strip("'\"")
    if not _SAFE_NAME.match(name) or shutil.which(name) is None:
        return _abstain("not_found", "no such command",
                        "Give me one installed command name.")
    code, out, err = _run_argv([name, "--help"])
    text = (out or err).strip()
    if not text:
        return _abstain("host_command_failed", "%s printed no help" % name,
                        "Try 'man %s' if the manual is installed." % name)
    return _host_done("%s --help" % name, text, {"tier": "read"})


def _man_answer(ctl, name):
    name = name.strip().strip("'\"")
    if not _SAFE_NAME.match(name) or shutil.which("man") is None:
        return _abstain("not_found", "no manual for that",
                        "Give me one installed command name.")
    env = dict(os.environ, MANPAGER="cat", PAGER="cat")
    try:
        proc = subprocess.run(["man", name], capture_output=True, text=True,
                              timeout=8, check=False, env=env)
        text = (proc.stdout or proc.stderr or "").strip()
        code = proc.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        text, code = str(exc), 127
    if code != 0 or not text:
        return _abstain("not_found", text or "no manual entry",
                        "Try '%s --help' instead." % name)
    return _host_done("man %s" % name, text, {"tier": "read"})


def _ps_answer(ctl):
    code, out, err = _run_argv(["ps", "-eo", "pid,comm,%cpu,%mem",
                               "--sort=-%cpu"])
    if code != 0 or not out.strip():
        return _abstain("host_command_failed", err.strip() or "ps failed",
                        "Name a file or folder instead.")
    lines = out.splitlines()
    text = "\n".join(lines[:16])
    return _host_done("ps", text, {"tier": "read"})


def _host_done(command, text, prov):
    prov = dict(prov)
    prov.update({"source": "safe_bash", "operation": command})
    return {"status": "done", "tool": "bash", "action": "inspect",
            "command": command, "stdout": text, "stderr": "",
            "exit_code": 0, "reply": text, "provenance": prov}


def _run_tests_offer(ctl, root, target):
    rel = _rel_target(root, target) if target else "."
    if rel is None:
        return _outside()
    return _abstain(
        "needs_explicit_run",
        "running tests executes code, so it is not a read-only file step",
        "I can list the test files under %s, read one, or run them only if "
        "you give me the exact command and confirm it." % rel,
        action="inspect")
