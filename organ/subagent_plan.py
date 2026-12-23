"""subagent_plan: deterministic decomposition of one request into crates.

Why this exists
---------------
``tool_system/crate.py`` already runs bounded tasks in isolated worktrees,
but nothing turns a Rebar request into a run spec: a caller had to write the
whole JSON contract by hand, and a hand-written plan is exactly where
overlapping path leases and unbounded fan-out sneak in.  This organ is the
planning half.  It validates the request, splits it into a small number of
tasks whose path leases are disjoint, and returns the plan as plain JSON.
The tool layer (``tool_system/rebar_subagents.py``) turns that plan into a
crate spec and executes it.

It never calls a model and never touches the filesystem.  The same request
and inputs always produce the same plan, which is what makes a run
reproducible and its provenance digest meaningful.

The plan is a bounded object, not a promise: ``max_tasks`` is capped, every
task needs at least one relative path it may touch, and two tasks may never
claim the same path.  A request that cannot be split that way is refused
with :class:`PlanError`; it is never silently widened.
"""
from __future__ import annotations

import hashlib
import json
import re

SCHEMA_VERSION = 1

#: The crate kinds a plan may declare.  Kept in step with crate_contract.KINDS;
#: the organ cannot import the tool layer, so the vocabulary is repeated here as
#: data and cross-checked by the tool layer's own validator.
KINDS = ("research", "edit", "experiment", "verify")

DEFAULTS = {"max_tasks": 4}
HARD_CAPS = {"max_tasks": 16}

MAX_GOAL = 4000
MAX_REQUEST = 8000
MAX_PATHS = 16
MAX_TASKS = HARD_CAPS["max_tasks"]
MAX_TARGETS = 256
MAX_VERIFY = 8

_SLUG = re.compile(r"[^a-z0-9]+")


class PlanError(ValueError):
    """The request cannot become a bounded, lease-safe plan."""


# --------------------------------------------------------------------------
# canonical data and small helpers
# --------------------------------------------------------------------------
def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest(obj):
    """SHA-256 of the canonical form; a string is hashed as its own text."""
    if not isinstance(obj, str):
        obj = _canonical(obj)
    return hashlib.sha256(obj.encode("utf-8")).hexdigest()


def _slug(text, limit=24):
    out = _SLUG.sub("-", str(text or "").strip().lower()).strip("-")
    return (out or "task")[:limit].strip("-") or "task"


#: Public aliases for the two helpers research_plan shares with this module.
def slug(text, limit=24):
    return _slug(text, limit)


def path_errors(path, label="path"):
    return _path_errors(path, label)


def _text_path(path):
    """One relative path as the lease matcher sees it: forward slashes."""
    return str(path or "").strip().replace("\\", "/").lstrip("./")


def _path_errors(path, label):
    if not isinstance(path, str) or not path.strip():
        return ["%s must be a non-empty string" % label]
    text = path.strip()
    errors = []
    if text.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", text):
        errors.append("%s must be relative, got %r" % (label, text))
    if "\\" in text:
        errors.append("%s must use forward slashes, got %r" % (label, text))
    if any(part == ".." for part in text.split("/")):
        errors.append("%s must not contain '..', got %r" % (label, text))
    if "\0" in text:
        errors.append("%s must not contain NUL" % label)
    return errors


def lease_prefix(path):
    """The top-level directory a path belongs to; the unit of a path lease."""
    text = _text_path(path).rstrip("/")
    if not text:
        return "."
    return text.split("/")[0] if "/" in text else text


def _literal_prefix(path):
    text = _text_path(path)
    match = re.search(r"[*?\[]", text)
    return (text[:match.start()] if match else text).rstrip("/")


def leases_overlap(left, right):
    """Conservative overlap: one literal prefix contains the other.

    The same rule crate_contract uses: two globs under one directory are
    treated as overlapping even when their suffixes are disjoint, because a
    false refusal costs one plan edit while a false allow costs two workers
    editing one file.  Sibling directories under a shared parent do not
    overlap - ``out/a`` and ``out/b`` are different files - so the comparison
    is on the whole literal prefix, not the top-level tree.
    """
    a, b = _literal_prefix(left), _literal_prefix(right)
    if a == b:
        return True
    return a.startswith(b + "/") or b.startswith(a + "/")


def lease_conflicts(tasks):
    """Every pair of tasks whose allowed paths could name the same file."""
    conflicts = []
    for i in range(len(tasks)):
        for j in range(i + 1, len(tasks)):
            for left in tasks[i].get("allowed_paths") or []:
                for right in tasks[j].get("allowed_paths") or []:
                    if leases_overlap(left, right):
                        conflicts.append({
                            "left": i, "right": j,
                            "left_path": left, "right_path": right,
                            "message": "tasks %d and %d both claim %r / %r"
                                       % (i, j, left, right),
                        })
    return conflicts


# --------------------------------------------------------------------------
# limits and task validation
# --------------------------------------------------------------------------
def normalize_limits(raw):
    """Merge plan limits; a value above a hard cap is refused, not clamped."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise PlanError("limits must be an object")
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise PlanError("unknown plan limit(s): %s" % ", ".join(unknown))
    out = dict(DEFAULTS)
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise PlanError("limit %s must be a positive integer, got %r"
                            % (key, value))
        if value > HARD_CAPS[key]:
            raise PlanError("limit %s %d exceeds the hard cap %d"
                            % (key, value, HARD_CAPS[key]))
        out[key] = value
    return out


def _normalize_verify(raw, label):
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PlanError("%s must be a list of checks" % label)
    if len(raw) > MAX_VERIFY:
        raise PlanError("%s has %d checks, max %d"
                        % (label, len(raw), MAX_VERIFY))
    out = []
    for i, check in enumerate(raw):
        if not isinstance(check, dict):
            raise PlanError("%s[%d] must be an object" % (label, i))
        name = check.get("name")
        if not isinstance(name, str) or not re.match(
                r"^[a-z0-9][a-z0-9_-]{0,31}$", name):
            raise PlanError("%s[%d].name must be a short lowercase slug"
                            % (label, i))
        argv = check.get("argv")
        if not isinstance(argv, list) or not argv or not all(
                isinstance(v, str) and v for v in argv):
            raise PlanError("%s[%d].argv must be a non-empty list of strings"
                            % (label, i))
        row = {"name": name, "argv": list(argv)}
        if check.get("timeout_s") is not None:
            row["timeout_s"] = check["timeout_s"]
        out.append(row)
    return out


def _path_list(raw, label):
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, list) or not raw:
        raise PlanError("%s must be a non-empty list of paths" % label)
    if len(raw) > MAX_PATHS:
        raise PlanError("%s has %d paths, max %d"
                        % (label, len(raw), MAX_PATHS))
    out = []
    for i, path in enumerate(raw):
        errors = _path_errors(path, "%s[%d]" % (label, i))
        if errors:
            raise PlanError("; ".join(errors))
        out.append(path.strip())
    return out


def normalize_task(raw, index, request="", default_verify=None):
    """One explicit subtask, filled with the plan's defaults and checked."""
    if not isinstance(raw, dict):
        raise PlanError("subtasks[%d] must be an object" % index)
    goal = raw.get("goal") or request
    if not isinstance(goal, str) or not goal.strip():
        raise PlanError("subtasks[%d] needs a goal" % index)
    goal = goal.strip()
    if len(goal) > MAX_GOAL:
        raise PlanError("subtasks[%d].goal is %d chars, max %d"
                        % (index, len(goal), MAX_GOAL))
    kind = raw.get("kind") or "edit"
    if kind not in KINDS:
        raise PlanError("subtasks[%d].kind must be one of %s"
                        % (index, ", ".join(KINDS)))
    paths = raw.get("allowed_paths", raw.get("paths"))
    allowed = _path_list(paths, "subtasks[%d].allowed_paths" % index)
    forbidden = _path_list(raw["forbidden_paths"],
                           "subtasks[%d].forbidden_paths" % index) \
        if raw.get("forbidden_paths") else []
    verify = _normalize_verify(
        raw.get("verify") if "verify" in raw else default_verify,
        "subtasks[%d].verify" % index)
    budget = raw.get("budget") or {}
    if not isinstance(budget, dict):
        raise PlanError("subtasks[%d].budget must be an object" % index)
    provenance = raw.get("provenance") or {}
    if not isinstance(provenance, dict):
        raise PlanError("subtasks[%d].provenance must be an object" % index)
    return {
        "id_hint": _slug(raw.get("id_hint") or kind),
        "kind": kind,
        "goal": goal,
        "allowed_paths": allowed,
        "forbidden_paths": forbidden,
        "verify": verify,
        "budget": dict(budget),
        "provenance": dict(provenance),
    }


# --------------------------------------------------------------------------
# decomposition
# --------------------------------------------------------------------------
def _target_groups(targets):
    """Group targets by top-level lease, preserving a deterministic order."""
    groups = {}
    for i, target in enumerate(targets):
        errors = _path_errors(target, "targets[%d]" % i)
        if errors:
            raise PlanError("; ".join(errors))
        groups.setdefault(lease_prefix(target), []).append(target.strip())
    return [{"lease": key, "paths": sorted(set(groups[key]))}
            for key in sorted(groups)]


def _bucket(groups, max_tasks):
    """Distribute disjoint groups over at most ``max_tasks`` buckets.

    Round-robin after sorting is deterministic, and every bucket keeps whole
    groups, so two buckets can never share a lease.
    """
    if not groups:
        return []
    count = min(max_tasks, len(groups))
    buckets = [[] for _ in range(count)]
    for i, group in enumerate(groups):
        buckets[i % count].append(group)
    return [bucket for bucket in buckets if bucket]


def decompose(request, targets=None, subtasks=None, limits=None,
              verify=None, kind="edit"):
    """Turn a request into a bounded, lease-disjoint plan.

    Two ways in, one shape out:

    * ``subtasks`` - an explicit decomposition (the caller already decided).
      Each task may carry its own goal, paths, verify and budget.
    * ``targets`` - the paths the work may touch.  They are grouped by their
      top-level directory and the groups are distributed over at most
      ``max_tasks`` buckets, so a plan never has two tasks editing one tree.

    ``verify`` is the default check list for tasks that do not declare one.
    A plan with no verification anywhere is still a valid plan; the tool
    layer adds its own baseline check and crate validates the final contract.
    """
    if request is None:
        request = ""
    if not isinstance(request, str):
        raise PlanError("request must be a string")
    request = request.strip()
    if len(request) > MAX_REQUEST:
        raise PlanError("request is %d chars, max %d"
                        % (len(request), MAX_REQUEST))
    limits = normalize_limits(limits)
    default_verify = _normalize_verify(verify, "verify")
    if targets is not None and subtasks is not None:
        raise PlanError("pass targets or subtasks, not both: two "
                        "decompositions would silently disagree")

    if subtasks is not None:
        if not isinstance(subtasks, list) or not subtasks:
            raise PlanError("subtasks must be a non-empty list")
        if len(subtasks) > limits["max_tasks"]:
            raise PlanError("subtasks has %d entries, max_tasks is %d"
                            % (len(subtasks), limits["max_tasks"]))
        tasks = [normalize_task(raw, i, request, default_verify)
                 for i, raw in enumerate(subtasks)]
        mode = "explicit"
    elif targets is not None:
        if isinstance(targets, str):
            targets = [targets]
        if not isinstance(targets, list) or not targets:
            raise PlanError("targets must be a non-empty list of paths")
        if len(targets) > MAX_TARGETS:
            raise PlanError("targets has %d entries, max %d"
                            % (len(targets), MAX_TARGETS))
        if kind not in KINDS:
            raise PlanError("kind must be one of %s" % ", ".join(KINDS))
        groups = _target_groups(targets)
        tasks = []
        for index, bucket in enumerate(_bucket(groups, limits["max_tasks"])):
            paths = sorted({path for group in bucket for path in group["paths"]})
            tasks.append({
                "id_hint": _slug(bucket[0]["lease"]),
                "kind": kind,
                "goal": request or "Work on %s" % ", ".join(paths),
                "allowed_paths": paths,
                "forbidden_paths": [],
                "verify": [dict(check) for check in default_verify],
                "budget": {},
                "provenance": {},
            })
        mode = "targets"
    else:
        raise PlanError(
            "decompose needs targets (the paths the work may touch) or "
            "explicit subtasks: a plan without a path lease is not bounded")

    conflicts = lease_conflicts(tasks)
    if conflicts:
        raise PlanError("overlapping path leases: %s"
                        % "; ".join(row["message"]
                                    for row in conflicts[:5]))

    plan = {
        "schema": SCHEMA_VERSION,
        "request": request,
        "mode": mode,
        "limits": limits,
        "tasks": tasks,
    }
    plan["digest"] = digest(plan)
    return plan


def plan_errors(plan):
    """Every reason an already-built plan object is not a bounded plan."""
    if not isinstance(plan, dict):
        return ["plan must be an object"]
    errors = []
    if plan.get("schema") != SCHEMA_VERSION:
        errors.append("schema must be %d" % SCHEMA_VERSION)
    try:
        limits = normalize_limits(plan.get("limits"))
    except PlanError as exc:
        limits = dict(DEFAULTS)
        errors.append(str(exc))
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        errors.append("tasks must be a non-empty list")
        tasks = []
    elif len(tasks) > limits["max_tasks"]:
        errors.append("tasks has %d entries, max_tasks is %d"
                      % (len(tasks), limits["max_tasks"]))
    for i, task in enumerate(tasks):
        if not isinstance(task, dict):
            errors.append("tasks[%d] must be an object" % i)
            continue
        if not isinstance(task.get("goal"), str) or not task["goal"].strip():
            errors.append("tasks[%d] needs a goal" % i)
        try:
            _path_list(task.get("allowed_paths"),
                       "tasks[%d].allowed_paths" % i)
        except PlanError as exc:
            errors.append(str(exc))
        try:
            _normalize_verify(task.get("verify"), "tasks[%d].verify" % i)
        except PlanError as exc:
            errors.append(str(exc))
    if isinstance(tasks, list):
        for row in lease_conflicts([t for t in tasks if isinstance(t, dict)]):
            errors.append(row["message"])
    stored = plan.get("digest")
    if stored is not None:
        actual = digest({key: value for key, value in plan.items()
                         if key != "digest"})
        if stored != actual:
            errors.append("plan digest does not match its content")
    return errors


def summary(plan):
    """A short, JSON-able view for a tool result or a log line."""
    return {
        "schema": plan.get("schema"),
        "mode": plan.get("mode"),
        "request": plan.get("request"),
        "tasks": [{"id_hint": task.get("id_hint"),
                   "kind": task.get("kind"),
                   "allowed_paths": task.get("allowed_paths"),
                   "verify": [check.get("name")
                              for check in task.get("verify") or []]}
                  for task in plan.get("tasks") or []],
        "limits": plan.get("limits"),
        "digest": plan.get("digest"),
    }
