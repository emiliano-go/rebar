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

from core_py import attest
from core_py.voice_lines import say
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
    text = (say(None, "shell.port_used", port=attest.read("tool", str(port))) if used
            else say(None, "shell.port_free", port=attest.read("tool", str(port))))
    return {"status": "done", "tool": "bash", "action": "inspect",
            "command": "port %d" % port, "stdout": text, "stderr": "",
            "exit_code": 0, "reply": text,
            "result": {"port": port, "in_use": used},
            "provenance": {"source": "safe_bash", "tier": "read",
                           "operation": "socket connect to localhost"}}


def _which_answer(ctl, name):
    if not _SAFE_NAME.match(name):
        return _abstain("bad_argument", say(None, "shell.not_a_command"),
                        say(None, "shell.plain_command"))
    found = shutil.which(name)
    text = (say(None, "shell.which", name=attest.read("tool", name), path=attest.read("tool", found)) if found
            else say(None, "shell.not_on_path", name=attest.read("tool", name)))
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
            return _abstain("not_found", say(None, "shell.nothing_there"),
                            say(None, "shell.check_path"))
        if kind == "file":
            res = engine.run("stat " + _q(rel))
            size = int((res.get("effects") or [{}])[0].get("size") or 0)
            total, files = size, [rel]
        else:
            entries = _walk(engine, rel)
            files = [e for e in entries if e[1] == "file"]
            total = sum(e[2] for e in files)
    text = say(None, "shell.size", bytes=attest.read("tool", str(total)), files=attest.read("tool", str(len(files))))
    return {"status": "done", "tool": "bash", "action": "inspect",
            "command": "du " + rel, "stdout": text, "stderr": "",
            "exit_code": 0, "reply": text,
            "result": {"total_bytes": total, "files": len(files)},
            "provenance": {"source": "safe_bash", "tier": "read",
                           "root": root, "operation": "sum of file sizes"}}


def _df_answer(ctl):
    code, out, err = _run_argv(["df", "-h"])
    if code != 0 or not out.strip():
        return _abstain("host_command_failed", attest.read("tool", err.strip()) or say(None, "shell.failed", name="df"),
                        say(None, "shell.ask_folder"))
    return _host_done("df -h", out, {"tier": "read"})


def _large_files(ctl, root, target):
    rel = _rel_target(root, target)
    if rel is None:
        return _outside()
    with _engine(ctl, root) as engine:
        kind = _kind(engine, rel)
        if kind is None:
            return _abstain("not_found", say(None, "shell.nothing_there"),
                            say(None, "shell.check_path"))
        if kind == "file":
            rows = [(rel, "file", int((engine.run("stat " + _q(rel))
                                       .get("effects") or [{}])[0].get("size")
                                       or 0))]
        else:
            rows = [e for e in _walk(engine, rel) if e[1] == "file"]
    rows = sorted(rows, key=lambda e: e[2], reverse=True)[:10]
    if not rows:
        text = say(None, "shell.no_files")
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
        return _abstain("not_a_repository", attest.read("tool", err.strip()) or say(None, "shell.failed", name="git"),
                        say(None, "shell.name_checkout"))
    text = out.strip() or (say(None, "shell.clean") if sub == "status"
                           else say(None, "shell.no_output"))
    return _host_done("git " + sub, text, {"tier": "read", "root": root})


def _help_answer(ctl, name):
    name = name.strip().strip("'\"")
    if not _SAFE_NAME.match(name) or shutil.which(name) is None:
        return _abstain("not_found", say(None, "shell.no_such_command"),
                        say(None, "shell.one_command"))
    code, out, err = _run_argv([name, "--help"])
    text = (out or err).strip()
    if not text:
        return _abstain("host_command_failed", say(None, "shell.no_help", name=attest.read("tool", name)),
                        say(None, "shell.try_man", name=attest.read("tool", name)))
    return _host_done("%s --help" % name, text, {"tier": "read"})


def _man_answer(ctl, name):
    name = name.strip().strip("'\"")
    if not _SAFE_NAME.match(name) or shutil.which("man") is None:
        return _abstain("not_found", say(None, "shell.no_manual"),
                        say(None, "shell.one_command"))
    env = dict(os.environ, MANPAGER="cat", PAGER="cat")
    try:
        proc = subprocess.run(["man", name], capture_output=True, text=True,
                              timeout=8, check=False, env=env)
        text = (proc.stdout or proc.stderr or "").strip()
        code = proc.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        text, code = str(exc), 127
    if code != 0 or not text:
        return _abstain("not_found", attest.read("tool", text) or say(None, "shell.no_manual_entry"),
                        say(None, "shell.try_help", name=attest.read("tool", name)))
    return _host_done("man %s" % name, text, {"tier": "read"})


def _ps_answer(ctl):
    code, out, err = _run_argv(["ps", "-eo", "pid,comm,%cpu,%mem",
                               "--sort=-%cpu"])
    if code != 0 or not out.strip():
        return _abstain("host_command_failed", attest.read("tool", err.strip()) or say(None, "shell.failed", name="ps"),
                        say(None, "shell.name_file"))
    lines = out.splitlines()
    text = "\n".join(lines[:16])
    return _host_done("ps", text, {"tier": "read"})


def _host_done(command, text, prov):
    attest.read("tool", [text, *text.splitlines()])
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
        say(None, "shell.tests_run"),
        say(None, "shell.tests_offer", path=attest.read("tool", rel)),
        action="inspect")
