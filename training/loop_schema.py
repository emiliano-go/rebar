#!/usr/bin/env python3
"""Shared contract for the offline RSI loop: root layout, row schemas, digests.

The loop is a file tree outside the checkout. Every stage reads JSONL from it
and writes JSONL back; nothing on the serving path imports this module, so the
loop can be wrong without making a turn wrong. The root is configurable
(``REBAR_LOOP_ROOT``, else ``$REBAR_DATA_ROOT/loop``) because tests and the
nightly job must never share one tree with production data.

A row is data, not a promise. ``validate_*`` is the one place that says which
fields a stage may rely on, and readers report malformed lines instead of
guessing at them: a failure silently dropped is a failure the loop will never
learn from. Verdicts are deliberately *not* a closed set here - capture has
grown verdicts before (``core_py/capture.py``) and a miner that dropped an
unknown one would quietly lose exactly the new failure it should study.
"""

import hashlib
import json
import os
import re
import tempfile
import time

SCHEMA_VERSION = 1

# The 0/1/2 contract is stage_gate.py's: 0 every clause held, 1 one did not,
# 2 the inputs could not be read. 3 is the loop's own "budget hit" answer, so a
# scheduler can tell a partial night from a failed one.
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

SPLITS = ("dev", "heldout", "canary")

# Named for documentation and reporting only. Mining groups by whatever
# verdict a row carries, so a new one is kept rather than rejected.
KNOWN_VERDICTS = (
    "accepted",
    "rejected",
    "copy_rejected",
    "no_proposal",
    "contract_rejected",
    "name_disagreement",
    "cross_tool",
)

ROOT_DIRS = (
    "events",
    "traces",
    "failures",
    "splits",
    "proposals",
    "candidates",
    "decisions",
    "baselines",
    "runs",
    "quarantine",
    "reports",
    "artifacts",
    "state",
)


class SchemaError(ValueError):
    """A row or artifact does not satisfy the loop contract."""


# --------------------------------------------------------------------- digest
def canonical(obj):
    """The exact bytes a digest is taken over: sorted keys, no whitespace."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest(obj):
    """SHA-256 of the canonical form. Strings are hashed as their own text."""
    if not isinstance(obj, str):
        obj = canonical(obj)
    return hashlib.sha256(obj.encode("utf-8")).hexdigest()


def short_digest(obj, n=16):
    return digest(obj)[:n]


def now_iso(now=None):
    """UTC second-resolution stamp; injectable so tests are deterministic."""
    stamp = time.time() if now is None else now
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stamp))


def utc_day(now=None):
    stamp = time.time() if now is None else now
    return time.strftime("%Y-%m-%d", time.gmtime(stamp))


# ----------------------------------------------------------------------- root
def loop_root(env=None):
    """The loop tree: explicit override, then the data root, then user data."""
    env = os.environ if env is None else env
    explicit = (env.get("REBAR_LOOP_ROOT") or "").strip()
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    data = (env.get("REBAR_DATA_ROOT") or "").strip()
    if data:
        return os.path.join(os.path.abspath(os.path.expanduser(data)), "loop")
    return os.path.expanduser("~/.local/share/rebar/loop")


def checkout_containing(path):
    """The nearest ancestor holding a .git entry, or None.

    A worktree's .git is a file, a normal checkout's is a directory; both mean
    the path is checkout state and the loop must not write there.
    """
    cur = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(cur, ".git")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def ensure_root(root):
    """Create the layout if needed and refuse a root inside a checkout."""
    root = os.path.abspath(root)
    owner = checkout_containing(root)
    if owner is not None:
        raise SchemaError(
            "loop root %s is inside checkout %s; the loop writes outside "
            "the checkout" % (root, owner))
    for name in ROOT_DIRS:
        os.makedirs(os.path.join(root, name), exist_ok=True)
    return root


# ----------------------------------------------------------------------- io
def read_json(path):
    """Read one JSON document. A missing or malformed file is an error."""
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:
        raise SchemaError("%s: %s" % (path, exc))


def write_json(path, obj):
    """Atomically replace a JSON document, so a reader never sees half a row."""
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".loop-", dir=folder or ".")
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


def append_jsonl(path, rows):
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path):
    """Read JSONL, raising OSError when the file itself is unreadable.

    Malformed *lines* are not fatal: they come back in ``problems`` with their
    line number, because a half-written tail is the normal crash shape and the
    rows before it are still good evidence.
    """
    rows = []
    problems = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                problems.append({"line": number, "error": str(exc)})
                continue
            if not isinstance(row, dict):
                problems.append({"line": number,
                                 "error": "row is %s, not an object"
                                          % type(row).__name__})
                continue
            rows.append(row)
    return rows, problems


def read_jsonl_safe(path):
    """Like read_jsonl, but a missing/unreadable path is a reported problem."""
    if not path or not os.path.exists(path):
        return [], [{"line": 0, "error": "missing: %s" % (path or "<unset>")}]
    try:
        return read_jsonl(path)
    except OSError as exc:
        return [], [{"line": 0, "error": str(exc)}]


# --------------------------------------------------------------------- text
def normalise_text(text):
    """Whitespace and case collapsed; the form used for every comparison."""
    return " ".join((text or "").split()).lower()


_SKELETON_RULES = (
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("url", re.compile(r"\b(?:https?://|www\.)\S+")),
    ("date", re.compile(r"\b\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b")),
    ("time", re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b")),
    ("amount", re.compile(r"[$€£]\s?\d+(?:[.,]\d+)?")),
    ("number", re.compile(r"\b\d+(?:[.,]\d+)?\b")),
    ("quoted", re.compile(r"\"[^\"]*\"|'[^']*'")),
)


def skeleton(text):
    """A coarse command template: values masked, word order kept.

    This is the leakage and split key. It is intentionally blunt - two rows
    with the same shape land in the same split even if their slots differ -
    because the cost of splitting one template across train and eval is a
    leaked evaluation, and the cost of over-grouping is only a smaller eval.
    """
    out = normalise_text(text)
    for name, pattern in _SKELETON_RULES:
        out = pattern.sub("{%s}" % name, out)
    return " ".join(out.split())


_SECRET_RULES = (
    ("api_key", re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{8,}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{8,}")),
    ("credential", re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*[^\s,;]+")),
    ("long_hex", re.compile(r"\b[0-9a-fA-F]{32,}\b")),
)


def redact(text):
    """Drop secret-shaped values before anything is stored.

    Returns ``(clean, kinds)``. This mirrors the imprint's privacy rule
    (``docs/architecture/memory.md``): the loop keeps what it needs to group a
    failure, never the credential that happened to sit beside it.
    """
    kinds = []
    out = text or ""
    for name, pattern in _SECRET_RULES:
        out, hits = pattern.subn("[redacted:%s]" % name, out)
        if hits:
            kinds.append(name)
    return out, kinds


def owner_hash(owner, salt=""):
    """A stable, salted handle for a user id; never the id itself."""
    if not owner:
        return None
    return "sha256:" + hashlib.sha256(
        ("%s\0%s" % (salt or "", owner)).encode("utf-8")).hexdigest()[:16]


def row_owner(row):
    """The owner handle a row carries, whichever shape it was written in.

    Mined failure rows have a top-level ``owner``; curated rows keep it under
    ``privacy.owner_hash`` because that section is the privacy contract. A
    split that read only one shape would treat the other as ``shared`` and
    merge two tenants - the bug the owner key exists to prevent.
    """
    if not isinstance(row, dict):
        return None
    return row.get("owner") or (row.get("privacy") or {}).get("owner_hash")


def owner_key(owner):
    """The grouping label for an owner handle: itself, or ``shared``.

    A capture row written before rows carried a user, or by a single-user
    deployment, has no owner. It is still a group - it just must never be
    merged into a named person's group, so it gets its own explicit label
    instead of the ambiguity of ``None`` (which a filter reads as "no
    filter").
    """
    return str(owner) if owner else "shared"


# ----------------------------------------------------------------- validation
def _require(row, fields, name):
    if not isinstance(row, dict):
        raise SchemaError("%s: row is %s, not an object"
                          % (name, type(row).__name__))
    for field in fields:
        if field not in row:
            raise SchemaError("%s: missing field %r" % (name, field))
    if row.get("schema", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise SchemaError("%s: unsupported schema %r"
                          % (name, row.get("schema")))
    return row


def _typed(row, name, field, kind, optional=False):
    if field not in row or row[field] is None:
        if optional:
            return
        raise SchemaError("%s: missing field %r" % (name, field))
    if not isinstance(row[field], kind):
        raise SchemaError("%s: field %r is %s, expected %s"
                          % (name, field, type(row[field]).__name__,
                             getattr(kind, "__name__", kind)))


def validate_event(row):
    _require(row, ("schema", "id", "at", "source", "kind", "summary"), "event")
    for field in ("id", "at", "source", "kind", "summary"):
        _typed(row, "event", field, str)
    _typed(row, "event", "ref", str, optional=True)
    _typed(row, "event", "owner", str, optional=True)
    _typed(row, "event", "payload", dict, optional=True)
    return row


def validate_failure(row):
    _require(row, ("schema", "id", "at", "text", "reason", "verdict",
                   "text_norm", "skeleton"), "failure")
    for field in ("id", "at", "text", "reason", "verdict", "text_norm",
                  "skeleton"):
        _typed(row, "failure", field, str)
    _typed(row, "failure", "source", dict, optional=True)
    _typed(row, "failure", "owner", str, optional=True)
    return row


def validate_curated(row):
    _require(row, ("schema", "id", "from", "text", "template", "split",
                   "split_key", "epoch", "verified_by"), "curated")
    for field in ("id", "from", "text", "template", "split_key"):
        _typed(row, "curated", field, str)
    if row["split"] not in SPLITS:
        raise SchemaError("curated: split %r is not one of %s"
                          % (row["split"], list(SPLITS)))
    if not isinstance(row["epoch"], int):
        raise SchemaError("curated: epoch must be an int")
    if not isinstance(row["verified_by"], list) or not row["verified_by"]:
        raise SchemaError("curated: verified_by must be a non-empty list")
    return row


def validate_manifest(row):
    _require(row, ("schema", "epoch", "created", "policy", "rows", "sha256",
                   "frozen_at"), "manifest")
    if not isinstance(row["epoch"], int):
        raise SchemaError("manifest: epoch must be an int")
    for field in ("rows", "sha256"):
        if not isinstance(row[field], dict):
            raise SchemaError("manifest: %r must be an object" % field)
        for split in SPLITS:
            if split not in row[field]:
                raise SchemaError("manifest: %r has no %r entry"
                                  % (field, split))
    return row


def validate_proposal(row):
    _require(row, ("schema", "id", "created", "epoch", "owner", "kind",
                   "worker", "dataset", "base", "budget", "policy",
                   "status"), "proposal")
    for field in ("id", "created", "owner", "kind", "worker", "status"):
        _typed(row, "proposal", field, str)
    if not isinstance(row["epoch"], int) or row["epoch"] < 1:
        raise SchemaError("proposal: epoch must be a positive int")
    for field in ("dataset", "base", "budget", "policy"):
        if not isinstance(row[field], dict):
            raise SchemaError("proposal: %r must be an object" % field)
    if not row["dataset"].get("digest"):
        raise SchemaError("proposal: dataset.digest is required")
    return row


def validate_candidate(row):
    _require(row, ("schema", "id", "proposal", "owner", "created", "worker",
                   "dataset_digest", "base_sha256", "ok", "metrics",
                   "lineage"), "candidate")
    for field in ("id", "proposal", "owner", "created", "worker",
                  "dataset_digest", "base_sha256"):
        _typed(row, "candidate", field, str)
    for field in ("ok",):
        if not isinstance(row[field], bool):
            raise SchemaError("candidate: %r must be a bool" % field)
    for field in ("metrics", "lineage"):
        if not isinstance(row[field], dict):
            raise SchemaError("candidate: %r must be an object" % field)
    return row


def validate_decision(row):
    _require(row, ("schema", "id", "proposal", "candidate", "owner", "at",
                   "exit", "verdict", "reasons", "gate", "promoted"),
            "decision")
    for field in ("id", "proposal", "candidate", "owner", "at", "verdict"):
        _typed(row, "decision", field, str)
    if row["exit"] not in EXIT_NAMES:
        raise SchemaError("decision: exit %r is not 0..3" % (row["exit"],))
    for field in ("reasons",):
        if not isinstance(row[field], list):
            raise SchemaError("decision: %r must be a list" % field)
    for field in ("gate",):
        if not isinstance(row[field], dict):
            raise SchemaError("decision: %r must be an object" % field)
    if not isinstance(row["promoted"], bool):
        raise SchemaError("decision: promoted must be a bool")
    return row


def validate_gate(row):
    _require(row, ("schema", "exit", "verdict", "reasons", "checks"), "gate")
    if row["exit"] not in EXIT_NAMES:
        raise SchemaError("gate: exit %r is not 0..3" % (row["exit"],))
    if not isinstance(row["reasons"], list):
        raise SchemaError("gate: reasons must be a list")
    if not isinstance(row["checks"], dict):
        raise SchemaError("gate: checks must be an object")
    return row
