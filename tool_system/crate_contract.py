"""crate: the bounded-task contract.

Vocabulary, defaults and hard caps shared by the crate orchestrator, plus the
validation of a run spec and one task contract.  The runtime lives in
:mod:`crate_runtime`, planning in :mod:`crate_plan`, integration in
:mod:`crate_merge`; ``crate.py`` re-exports all of them.
"""

import fnmatch
import os
import re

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

class CrateError(RuntimeError):
    """The crate root, a worktree, or an IO operation is not usable."""


class ContractError(CrateError):
    """A run spec or task contract violates the bounded-task contract."""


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
