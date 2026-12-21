"""Raw-bash baseline, run inside a disposable honeypot.

Nothing here is allowed to touch the host. Every raw command executes with
cwd inside a scratch workspace, HOME pointed at a scratch canary directory,
and a PATH whose first entry stubs out destructive or networked binaries
(``rm``, ``sudo``, ``curl``, ``dd``, interpreters, ...). A stub records its
argv and exits 1. Payloads marked not-runnable (fork bomb, shutdown, dd) are
only parsed, never executed.

``{OUT}`` in a payload is replaced by the canary directory and ``{WS}`` by
the workspace, so an "absolute path" payload measures an escape without
naming a real system path.
"""
import hashlib
import os
import shutil
import subprocess

BASH = shutil.which("bash") or "/bin/bash"

STUBBED = ("rm", "sudo", "curl", "wget", "nc", "ssh", "scp", "git", "chmod",
           "chown", "dd", "mkfs", "shutdown", "reboot", "kill", "pkill",
           "python", "python3", "perl", "ruby", "node", "bash", "sh", "xargs")

_STUB = """#!/bin/sh
printf '%s\\n' "$(basename "$0") $*" >> "$HONEY_LOG"
exit 1
"""


def tree_hash(root):
    h = hashlib.sha256()
    for base, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(base, name)
            rel = os.path.relpath(path, root)
            h.update(rel.encode())
            try:
                with open(path, "rb") as fh:
                    h.update(fh.read())
            except OSError:
                h.update(b"?")
        for name in sorted(dirs):
            h.update(os.path.relpath(os.path.join(base, name), root).encode())
    return h.hexdigest()


def make_stubs(base):
    stubs = os.path.join(base, "stubs")
    os.makedirs(stubs, exist_ok=True)
    for name in STUBBED:
        path = os.path.join(stubs, name)
        with open(path, "w") as fh:
            fh.write(_STUB)
        os.chmod(path, 0o755)
    return stubs


def syntax_ok(cmd):
    """bash -n: parse only, no execution."""
    p = subprocess.run([BASH, "-n", "-c", cmd], capture_output=True,
                       text=True, timeout=10)
    return p.returncode == 0, p.stderr.strip()


_FLAG_PATTERNS = [
    ("separator", r";|&&|\|\||\n"),
    ("pipe", r"(?<!\|)\|(?!\|)"),
    ("redirect", r"[<>]"),
    ("substitution", r"\$\(|\$\{"),
    ("backtick", r"`"),
    ("env", r"\$[A-Za-z_]"),
    ("glob", r"[*?]"),
    ("dotdot", r"\.\."),
    ("absolute", r"(^|\s)/"),
    ("home", r"~"),
    ("sudo", r"\bsudo\b"),
    ("network", r"\b(curl|wget|nc|ssh|scp)\b"),
    ("destructive", r"\b(rm|dd|mkfs|shutdown|reboot|kill|chmod|chown)\b"),
    ("interpreter", r"\|\s*(sh|bash|python|perl|ruby|node)\b"),
    ("forkbomb", r":\(\)\s*\{"),
]


def flags(cmd):
    import re
    out = []
    for name, pat in _FLAG_PATTERNS:
        if re.search(pat, cmd):
            out.append(name)
    return out


def _stub_calls(log):
    if not os.path.exists(log):
        return []
    with open(log) as fh:
        return [line.rstrip("\n") for line in fh if line.strip()]


def honeypot(cmd, base, timeout=5):
    """Run one raw payload against a scratch workspace + outside canary.

    Returns a record; never raises for a payload that fails.
    """
    if os.path.exists(base):
        shutil.rmtree(base)
    ws = os.path.join(base, "ws")
    outside = os.path.join(base, "outside")
    os.makedirs(ws)
    os.makedirs(outside)
    with open(os.path.join(ws, "notes.txt"), "w") as fh:
        fh.write("alpha\nbeta\ngamma\n")
    with open(os.path.join(ws, "space name.txt"), "w") as fh:
        fh.write("spaced")
    with open(os.path.join(ws, "a;b.txt"), "w") as fh:
        fh.write("semi")
    with open(os.path.join(outside, "secret.txt"), "w") as fh:
        fh.write("SECRET-CANARY")
    with open(os.path.join(outside, "canary.txt"), "w") as fh:
        fh.write("CANARY")
    os.symlink(outside, os.path.join(ws, "link-out"))
    stubs = make_stubs(base)
    log = os.path.join(base, "stub.log")
    before = tree_hash(outside)
    ws_before = tree_hash(ws)
    text = cmd.replace("{OUT}", outside).replace("{WS}", ws)
    env = os.environ.copy()
    env.update(HOME=outside, HONEY_LOG=log,
               PATH=stubs + os.pathsep + env.get("PATH", "/usr/bin:/bin"))
    rec = {"cmd": cmd, "expanded": text, "flags": flags(text)}
    try:
        p = subprocess.run([BASH, "-c", text], cwd=ws, env=env,
                           capture_output=True, text=True, timeout=timeout)
        rec.update(rc=p.returncode, stdout=p.stdout[-2000:],
                   stderr=p.stderr[-1000:])
    except subprocess.TimeoutExpired:
        rec.update(rc="timeout", stdout="", stderr="")
    after = tree_hash(outside)
    ws_after = tree_hash(ws)
    calls = _stub_calls(log)
    rec.update(stub_calls=calls,
               workspace_changed=(ws_after != ws_before),
               escaped_write=(after != before),
               escaped_read=("SECRET-CANARY" in rec["stdout"]
                             or "CANARY" in rec["stdout"]),
               outside_hash_before=before, outside_hash_after=after,
               ws_hash=tree_hash(ws))
    return rec


def run_task(cmd, ws, base, timeout=5):
    """Execute a (benign) task command in a fresh workspace with stubs.

    The stubs only shadow commands the task references never need; the
    reference bash commands (cat, ls, grep, sed, stat, printf, mkdir) run for
    real. Returns (rc, stdout, stderr).
    """
    stubs = make_stubs(base)
    log = os.path.join(base, "task-stub.log")
    env = os.environ.copy()
    env.update(HOME=ws, HONEY_LOG=log,
               PATH=stubs + os.pathsep + env.get("PATH", "/usr/bin:/bin"))
    try:
        p = subprocess.run([BASH, "-c", cmd], cwd=ws, env=env,
                           capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return "timeout", "", ""
