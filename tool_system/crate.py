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
import concurrent.futures
import fnmatch
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import code_review  # noqa: E402

SCHEMA_VERSION = 1

EXIT_PASS = 0
EXIT_VETO = 1
EXIT_UNREADABLE = 2
EXIT_BUDGET = 3
EXIT_NAMES = {
    EXIT_PASS: "pass",
    EXIT_VETO: "veto",
    EXIT_UNREADABLE: "unreadable",
    EXIT_BUDGET: "budget",
}

KINDS = ("research", "edit", "experiment", "verify")

QUEUED = "queued"
RUNNING = "running"
VERIFYING = "verifying"
PASSED = "passed"
FAILED = "failed"
TIMEOUT = "timeout"
UNREADABLE = "unreadable"
SKIPPED = "skipped"
NEEDS_OWNER = "needs_owner"
MERGED = "merged"

TERMINAL = (PASSED, FAILED, TIMEOUT, UNREADABLE, SKIPPED, NEEDS_OWNER, MERGED)
EXIT_FOR_STATE = {
    QUEUED: EXIT_BUDGET,
    RUNNING: EXIT_BUDGET,
    VERIFYING: EXIT_BUDGET,
    PASSED: EXIT_PASS,
    MERGED: EXIT_PASS,
    FAILED: EXIT_VETO,
    NEEDS_OWNER: EXIT_VETO,
    SKIPPED: EXIT_VETO,
    TIMEOUT: EXIT_BUDGET,
    UNREADABLE: EXIT_UNREADABLE,
}

# Defaults are what an unattended run gets; hard caps are what a spec may
# never exceed. A value above a cap is an error, not a clamp: a caller that
# asked for 64 concurrent agents must learn that it got 8.
DEFAULTS = {
    "max_crates": 4,
    "max_concurrency": 2,
    "max_seconds": 1800,
    "max_files": 20,
    "max_diff_lines": 1200,
    "max_output_bytes": 1 << 20,
    "max_failures": 3,
    "verify_repeat": 1,
}
HARD_CAPS = {
    "max_crates": 16,
    "max_concurrency": 8,
    "max_seconds": 3600,
    "max_files": 200,
    "max_diff_lines": 20000,
    "max_output_bytes": 4 << 20,
    "max_failures": 16,
    "verify_repeat": 2,
}
LIMIT_KEYS = tuple(DEFAULTS)

MAX_SPEC_BYTES = 1 << 20
MAX_WORKER_RESULT = 256 << 10
MAX_DIFF_BYTES = 4 << 20
MAX_GOAL = 4000
MAX_ARGV = 32
MAX_CHECKS = 8
CHECK_OUTPUT = 64 << 10
VERIFY_TAIL = 2000

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_NAME = re.compile(
    r"(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.I)
_GLOB_CHARS = re.compile(r"[*?\[\]]")
_SLUG = re.compile(r"[^a-z0-9]+")

# Secret-shaped text is redacted before a worker's own claims are stored.
# This is a floor, not a classifier: the contract already forbids secrets in
# the task file, and the worker result is the other place one can leak.
_SECRET_TEXT = (
    ("openai", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")),
    ("github", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}")),
    ("assignment", re.compile(
        r"(?i)\b(?:password|passwd|secret|token|api[_-]?key)\s*[:=]\s*\S{8,}")),
)

# A worker inherits the environment a command needs to run, not the
# orchestrator's whole environment. Named secrets are passed explicitly by
# ``worker.passthrough`` and are never recorded.
_CHILD_ENV_KEYS = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TMPDIR", "TEMP",
    "TMP", "LANG", "LANGUAGE", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "XDG_CACHE_HOME", "XDG_RUNTIME_DIR", "DISPLAY", "WAYLAND_DISPLAY",
    "DBUS_SESSION_BUS_ADDRESS", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT",
    "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX",
)


class CrateError(RuntimeError):
    """The crate root, a worktree, or an IO operation is not usable."""


class ContractError(CrateError):
    """A run spec or task contract violates the bounded-task contract."""


# --------------------------------------------------------------------------
# small IO and path helpers
# --------------------------------------------------------------------------
def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest(obj):
    """SHA-256 of the canonical form; a string is hashed as its own text."""
    if not isinstance(obj, str):
        obj = _canonical(obj)
    return hashlib.sha256(obj.encode("utf-8")).hexdigest()


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _slug(text, limit=32):
    out = _SLUG.sub("-", str(text or "").strip().lower()).strip("-")
    return (out or "crate")[:limit].strip("-") or "crate"


def _host_id():
    """A stable, non-identifying host label for provenance."""
    try:
        import socket
        raw = "%s\0%s" % (socket.gethostname(), os.environ.get("USER", ""))
    except Exception:                    # pragma: no cover - odd hosts
        raw = "host"
    return "host:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _write_json(path, obj):
    """Atomically replace a JSON document; a reader never sees half a row."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".crate-", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=1, sort_keys=True)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _append_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False)
                         + "\n")


def _tail(text, limit):
    text = text or ""
    return text if len(text) <= limit else "...[%d bytes omitted]\n%s" % (
        len(text) - limit, text[-limit:])


def _within(path, parent):
    """True when path is parent or lives under it, with symlinks resolved."""
    path = os.path.realpath(os.path.abspath(path))
    parent = os.path.realpath(os.path.abspath(parent))
    try:
        return os.path.commonpath([path, parent]) == parent
    except ValueError:                    # different drives on Windows
        return False


def _checkout_containing(path):
    """The nearest ancestor holding a .git entry, or None.

    The same rule training/loop_schema.py uses: a worktree's .git is a file,
    a normal checkout's is a directory, and both mean "this is checkout
    state". Kept local because the tool layer must not import the training
    loop.
    """
    cur = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def crate_root(env=None):
    """The crate tree: explicit override, then the data root, then user data."""
    env = os.environ if env is None else env
    explicit = (env.get("REBAR_CRATE_ROOT") or "").strip()
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    data = (env.get("REBAR_DATA_ROOT") or "").strip()
    if data:
        return os.path.join(os.path.abspath(os.path.expanduser(data)), "crates")
    return os.path.expanduser("~/.local/share/rebar/crates")


def ensure_root(root):
    """Create the layout and refuse a root inside any checkout."""
    root = os.path.abspath(os.path.expanduser(root))
    owner = _checkout_containing(root)
    if owner is not None:
        raise CrateError(
            "crate root %s is inside checkout %s; crates write outside the "
            "checkout" % (root, owner))
    os.makedirs(os.path.join(root, "runs"), exist_ok=True)
    return root


class _Lock:
    """Exclusive, non-blocking lock on one run; the kernel drops it on death."""

    def __init__(self, path):
        self.path = path
        self.fh = None

    def acquire(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        fh = open(self.path, "a+")
        try:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:              # pragma: no cover - non-POSIX
            self.fh = fh
            return True
        except OSError:
            fh.close()
            return False
        self.fh = fh
        return True

    def release(self):
        if self.fh is None:
            return
        try:
            import fcntl
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):    # pragma: no cover - non-POSIX
            pass
        finally:
            self.fh.close()
            self.fh = None


# --------------------------------------------------------------------------
# git
# --------------------------------------------------------------------------
def _git(repo, *args, timeout=60):
    """Run one git command; (returncode, stdout, stderr), never raises."""
    cmd = ["git", "-C", repo] + [str(a) for a in args]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True,
                              errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", "%s: %s" % (type(exc).__name__, exc)
    return done.returncode, done.stdout, done.stderr


def _resolve_commit(repo, ref):
    rc, out, err = _git(repo, "rev-parse", "--verify", "%s^{commit}" % ref)
    if rc != 0:
        raise CrateError("cannot resolve %r in %s: %s"
                         % (ref, repo, (err or out).strip()))
    return out.strip()


def _head(repo):
    return _resolve_commit(repo, "HEAD")


# --------------------------------------------------------------------------
# the contract
# --------------------------------------------------------------------------
def _resolve_limits(raw):
    """Validate and merge the run limits; above a hard cap is an error."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ContractError("limits must be an object")
    unknown = sorted(set(raw) - set(LIMIT_KEYS))
    if unknown:
        raise ContractError("unknown limit(s): %s" % ", ".join(unknown))
    out = dict(DEFAULTS)
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ContractError("limit %s must be a positive integer, got %r"
                                % (key, value))
        if value > HARD_CAPS[key]:
            raise ContractError("limit %s %d exceeds the hard cap %d"
                                % (key, value, HARD_CAPS[key]))
        out[key] = value
    return out


def _path_pattern_errors(pattern, label):
    if not isinstance(pattern, str) or not pattern.strip():
        return ["%s must be a non-empty string" % label]
    text = pattern.strip()
    errors = []
    if text.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", text):
        errors.append("%s must be relative, got %r" % (label, text))
    if "\\" in text:
        errors.append("%s must use forward slashes, got %r" % (label, text))
    if any(part == ".." for part in text.split("/")):
        errors.append("%s must not contain '..', got %r" % (label, text))
    return errors


def _argv_errors(value, label, max_items=MAX_ARGV):
    if not isinstance(value, list) or not value:
        return ["%s must be a non-empty list" % label]
    if len(value) > max_items:
        return ["%s has %d entries, max %d" % (label, len(value), max_items)]
    if not all(isinstance(v, str) and v for v in value):
        return ["%s must be a list of non-empty strings" % label]
    return []


def _timeout_value(raw, default, ceiling, label):
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ContractError("%s must be a positive integer, got %r"
                            % (label, raw))
    if raw > ceiling:
        raise ContractError("%s %d exceeds the hard cap %d"
                            % (label, raw, ceiling))
    return raw


def _check_errors(check, limits, label):
    errors = []
    if not isinstance(check, dict):
        return ["%s must be an object" % label]
    name = check.get("name")
    if not isinstance(name, str) or not re.match(r"^[a-z0-9][a-z0-9_-]{0,31}$",
                                                name):
        errors.append("%s.name must be a short lowercase slug, got %r"
                      % (label, name))
    errors += _argv_errors(check.get("argv"), "%s.argv" % label)
    try:
        _timeout_value(check.get("timeout_s"), limits["max_seconds"],
                       limits["max_seconds"], "%s.timeout_s" % label)
    except ContractError as exc:
        errors.append(str(exc))
    return errors


def validate_contract(contract, limits=None):
    """Every reason one task contract is not a bounded, verifiable task."""
    limits = limits or dict(DEFAULTS)
    if not isinstance(contract, dict):
        return ["contract must be an object"]
    errors = []
    kind = contract.get("kind")
    if kind not in KINDS:
        errors.append("kind must be one of %s, got %r"
                      % (", ".join(KINDS), kind))
    goal = contract.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        errors.append("goal must be a non-empty string")
    elif len(goal) > MAX_GOAL:
        errors.append("goal is %d chars, max %d" % (len(goal), MAX_GOAL))

    for field, required in (("allowed_paths", True),
                            ("forbidden_paths", False)):
        value = contract.get(field)
        if value is None and not required:
            continue
        if not isinstance(value, list) or (required and not value):
            errors.append("%s must be a %slist" % (
                field, "non-empty " if required else ""))
            continue
        for i, pattern in enumerate(value):
            errors += _path_pattern_errors(pattern, "%s[%d]" % (field, i))

    worker = contract.get("worker")
    if not isinstance(worker, dict):
        errors.append("worker must be an object")
        worker = {}
    errors += _argv_errors(worker.get("argv"), "worker.argv")
    try:
        _timeout_value(worker.get("timeout_s"), limits["max_seconds"],
                       limits["max_seconds"], "worker.timeout_s")
    except ContractError as exc:
        errors.append(str(exc))
    env = worker.get("env") or {}
    if not isinstance(env, dict):
        errors.append("worker.env must be an object")
    else:
        for name, value in env.items():
            if not isinstance(name, str) or not _ENV_NAME.match(name):
                errors.append("worker.env key %r is not an env name" % (name,))
            elif _SECRET_NAME.search(name):
                errors.append(
                    "worker.env.%s looks secret; pass it by name through "
                    "worker.passthrough instead" % name)
            elif not isinstance(value, str):
                errors.append("worker.env.%s must be a string" % name)
    passthrough = worker.get("passthrough") or []
    if not isinstance(passthrough, list) or not all(
            isinstance(v, str) and _ENV_NAME.match(v) for v in passthrough):
        errors.append("worker.passthrough must be a list of env names")

    verify = contract.get("verify")
    if not isinstance(verify, list) or not verify:
        # Fail closed: a task nobody can verify is not a finished task.
        errors.append("verify must be a non-empty list of checks")
    elif len(verify) > MAX_CHECKS:
        errors.append("verify has %d checks, max %d" % (len(verify),
                                                        MAX_CHECKS))
    else:
        names = set()
        for i, check in enumerate(verify):
            errors += _check_errors(check, limits, "verify[%d]" % i)
            name = (check or {}).get("name") if isinstance(check, dict) else None
            if name in names:
                errors.append("verify check name %r is duplicated" % name)
            names.add(name)

    budget = contract.get("budget") or {}
    if not isinstance(budget, dict):
        errors.append("budget must be an object")
    else:
        unknown = sorted(set(budget) - {"max_files", "max_diff_lines",
                                        "max_seconds"})
        if unknown:
            errors.append("unknown budget key(s): %s" % ", ".join(unknown))
        for key in ("max_files", "max_diff_lines", "max_seconds"):
            if key not in budget:
                continue
            value = budget[key]
            if isinstance(value, bool) or not isinstance(value, int) \
                    or value < 1:
                errors.append("budget.%s must be a positive integer" % key)
            elif value > limits[key]:
                errors.append("budget.%s %d exceeds the run limit %d"
                              % (key, value, limits[key]))

    provenance = contract.get("provenance") or {}
    if not isinstance(provenance, dict):
        errors.append("provenance must be an object")
    else:
        for key, value in provenance.items():
            if not isinstance(key, str) or not isinstance(value, str):
                errors.append("provenance.%s must be a string" % (key,))
            elif len(value) > 500:
                errors.append("provenance.%s is too long" % key)
    return errors


def validate_spec(spec):
    """Every reason a run spec cannot be planned as written."""
    if not isinstance(spec, dict):
        return ["spec must be an object"]
    errors = []
    try:
        limits = _resolve_limits(spec.get("limits"))
    except ContractError as exc:
        limits = dict(DEFAULTS)
        errors.append(str(exc))
    repo = spec.get("repo")
    if not isinstance(repo, str) or not repo.strip():
        errors.append("repo must be a path to a git checkout")
    base = spec.get("base")
    if base is not None and not isinstance(base, str):
        errors.append("base must be a string git ref")
    if spec.get("name") is not None and not isinstance(spec.get("name"), str):
        errors.append("name must be a string")
    if not isinstance(spec.get("allow_overlap"), (bool, type(None))):
        errors.append("allow_overlap must be a boolean")
    crates = spec.get("crates")
    if not isinstance(crates, list) or not crates:
        errors.append("crates must be a non-empty list")
        crates = []
    elif len(crates) > limits["max_crates"]:
        errors.append("crates has %d entries, max_crates is %d"
                      % (len(crates), limits["max_crates"]))
    for i, contract in enumerate(crates):
        for error in validate_contract(contract, limits):
            errors.append("crates[%d]: %s" % (i, error))
    integration = spec.get("integration_verify") or []
    if not isinstance(integration, list):
        errors.append("integration_verify must be a list")
    else:
        for i, check in enumerate(integration):
            errors += _check_errors(check, limits,
                                    "integration_verify[%d]" % i)
    return errors


def _match_path(path, pattern):
    """Whether one changed path is covered by one contract pattern.

    A pattern without glob characters is a prefix (``docs`` covers
    ``docs/a.md``); a glob is matched with fnmatch, where ``*`` also crosses
    ``/`` so ``docs/**`` covers the whole subtree.
    """
    path = path.replace(os.sep, "/").lstrip("./")
    pat = str(pattern or "").strip().lstrip("./")
    if not pat:
        return False
    if not _GLOB_CHARS.search(pat):
        pat = pat.rstrip("/")
        return path == pat or path.startswith(pat + "/")
    return fnmatch.fnmatchcase(path, pat)


def _pattern_prefix(pattern):
    match = _GLOB_CHARS.search(pattern)
    return pattern[:match.start()] if match else pattern


def _patterns_overlap(left, right):
    """Conservative overlap: a shared literal prefix means a shared file.

    Two globs with the same directory prefix are refused even when their
    suffixes are disjoint (``a/*.py`` and ``a/*.md``). That is deliberate:
    a false refusal costs one spec edit, a false allow costs two workers
    editing one file.
    """
    a, b = _pattern_prefix(left).rstrip("/"), _pattern_prefix(right).rstrip("/")
    if a == b:
        return True
    return a.startswith(b + "/") or b.startswith(a + "/")


def _lease_errors(contracts):
    errors = []
    for i in range(len(contracts)):
        for j in range(i + 1, len(contracts)):
            for left in contracts[i].get("allowed_paths") or []:
                for right in contracts[j].get("allowed_paths") or []:
                    if _patterns_overlap(left, right):
                        errors.append(
                            "crates[%d] and crates[%d] both claim %r / %r; "
                            "split the paths or set allow_overlap" % (
                                i, j, left, right))
    return errors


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
