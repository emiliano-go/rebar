"""Structured JSON plan path: validate, preview, execute, undo.

A plan is a small JSON envelope::

    {"version": 1,
     "summary": "bump the price and fix the name",
     "steps": [{"dsl": "edit prices.csv replace 10 with 12", "why": "..."},
               {"verb": "replace", "args": {"path": "prices.csv",
                                            "old": "ann", "new": "anne"}}]}

Every step becomes one line of the same DSL the engine already interprets,
so a plan inherits the engine's confinement, limits, journal and undo.  The
plan layer adds:

* schema validation (version, step cap, known step keys, typed args);
* a shadow-workspace preview: the plan really runs against a copy of the
  workspace, so dependent steps (write then edit) are previewed correctly
  while the real workspace is untouched;
* a destructive-operation gate: ``remove``, ``rmdir``, ``move``, ``copy`` and
  ``delete`` require ``approve=True`` after a preview;
* transactional execution (the engine rolls back on a failed step) and an
  ``undo`` count for a successful plan.

Nothing in a plan can name a verb outside the engine's allowlist; rendering a
structured step produces text that is re-parsed by the engine, never trusted.
"""
import hashlib
import json
import os
import shutil
import tempfile

from . import dsl
from .engine import Blocked, Engine, Policy

PLAN_VERSION = 1
MAX_STEPS = 32
_TOP_KEYS = {"version", "steps", "summary", "intent", "notes"}
_STEP_KEYS = {"dsl", "verb", "args", "why", "intent", "note"}
_DESTRUCTIVE_VERBS = frozenset(("remove", "rmdir", "move", "copy", "delete"))
_READ_ONLY = frozenset(("read", "head", "tail", "list", "stat", "search",
                       "count", "diff"))

# verb -> (required arg names, optional arg names)
_SCHEMA = {
    "read": (("path",), ("start", "end")),
    "head": (("n", "path"), ()),
    "tail": (("n", "path"), ()),
    "list": ((), ("path",)),
    "stat": (("path",), ()),
    "search": (("path", "pattern"), ()),
    "count": (("path",), ("pattern",)),
    "diff": (("path", "other"), ()),
    "write": (("path", "content"), ()),
    "append": (("path", "content"), ()),
    "edit": (("path", "old", "new"), ()),
    "replace": (("path", "old", "new"), ()),
    "insert": (("path", "line", "content"), ("side",)),
    "delete": (("path", "start", "end"), ()),
    "copy": (("src", "dst"), ()),
    "move": (("src", "dst"), ()),
    "remove": (("path",), ()),
    "rmdir": (("path",), ()),
    "mkdir": (("path",), ()),
    "mkdirs": (("path",), ()),
    "undo": ((), ("n",)),
}


class PlanError(Blocked):
    """A malformed or refused plan (same shape as an engine Blocked)."""


def _one_line(text, what):
    if not isinstance(text, str):
        raise PlanError("plan_type", "%s must be a string" % what)
    if "\n" in text or "\r" in text:
        raise PlanError("plan_injection",
                        "%s must be one line, not several commands" % what)
    if not text.strip():
        raise PlanError("plan_empty", "%s is empty" % what)
    return text.strip()


def _arg(args, key, verb, required):
    if key not in args:
        if required:
            raise PlanError("plan_schema", "%s needs %r" % (verb, key))
        return None
    value = args[key]
    if isinstance(value, bool) or value is None:
        raise PlanError("plan_schema", "%s.%s has a bad type" % (verb, key))
    if isinstance(value, (int, float)):
        return str(value)
    if not isinstance(value, str):
        raise PlanError("plan_schema", "%s.%s must be text" % (verb, key))
    return value


def _render_step(verb, args):
    if verb not in _SCHEMA:
        raise PlanError("verb_not_allowed", verb)
    required, optional = _SCHEMA[verb]
    if not isinstance(args, dict):
        raise PlanError("plan_schema", "%s args must be an object" % verb)
    unknown = set(args) - set(required) - set(optional)
    if unknown:
        raise PlanError("plan_schema",
                        "%s has unknown args: %s" % (verb, sorted(unknown)))
    a = {key: _arg(args, key, verb, key in required)
         for key in set(required) | set(optional)}
    q = dsl.quote
    if verb == "read":
        if (a.get("start") is None) != (a.get("end") is None):
            raise PlanError("plan_schema", "read needs both start and end")
        if a.get("start") is not None:
            return "read %s lines %s-%s" % (q(a["path"]), a["start"],
                                            a["end"])
        return "read %s" % q(a["path"])
    if verb in ("head", "tail"):
        return "%s %s %s" % (verb, a["n"], q(a["path"]))
    if verb == "list":
        return "list %s" % q(a.get("path") or ".")
    if verb in ("stat", "remove", "rmdir", "mkdir", "mkdirs"):
        return "%s %s" % (verb, q(a["path"]))
    if verb == "search":
        return "search %s for %s" % (q(a["path"]), q(a["pattern"]))
    if verb == "count":
        out = "count %s" % q(a["path"])
        if a.get("pattern") is not None:
            out += " for %s" % q(a["pattern"])
        return out
    if verb == "diff":
        return "diff %s to %s" % (q(a["path"]), q(a["other"]))
    if verb == "write":
        return "write %s with %s" % (q(a["path"]), q(a["content"]))
    if verb == "append":
        return "append %s to %s" % (q(a["content"]), q(a["path"]))
    if verb in ("edit", "replace"):
        if verb == "replace":
            return "replace %s all %s with %s" % (q(a["path"]), q(a["old"]),
                                                  q(a["new"]))
        return "edit %s replace %s with %s" % (q(a["path"]), q(a["old"]),
                                               q(a["new"]))
    if verb == "insert":
        side = a.get("side") or "after"
        if side not in ("after", "before"):
            raise PlanError("plan_schema", "insert.side is after or before")
        return "insert %s %s %s with %s" % (q(a["path"]), side, a["line"],
                                            q(a["content"]))
    if verb == "delete":
        return "delete %s lines %s-%s" % (q(a["path"]), a["start"], a["end"])
    if verb in ("copy", "move"):
        return "%s %s to %s" % (verb, q(a["src"]), q(a["dst"]))
    if verb == "undo":
        return "undo %s" % (a.get("n") or "1")
    raise PlanError("plan_schema", "no renderer for %s" % verb)


def _normalize_step(step, index):
    if isinstance(step, str):
        return {"dsl": _one_line(step, "step %d" % index), "why": ""}
    if not isinstance(step, dict):
        raise PlanError("plan_schema", "step %d must be a string or object"
                        % index)
    unknown = set(step) - _STEP_KEYS
    if unknown:
        raise PlanError("plan_schema",
                        "step %d has unknown keys: %s" % (index, sorted(unknown)))
    why = step.get("why") or step.get("intent") or step.get("note") or ""
    if not isinstance(why, str):
        raise PlanError("plan_schema", "step %d why must be text" % index)
    has_dsl = "dsl" in step
    has_op = "verb" in step or "args" in step
    if has_dsl == has_op:
        raise PlanError("plan_schema",
                        "step %d needs exactly one of dsl or verb+args"
                        % index)
    if has_dsl:
        dsl_text = _one_line(step["dsl"], "step %d dsl" % index)
    else:
        verb = step.get("verb")
        if not isinstance(verb, str):
            raise PlanError("plan_schema", "step %d verb must be text" % index)
        dsl_text = _one_line(_render_step(verb.lower(), step.get("args", {})),
                             "step %d rendered" % index)
    return {"dsl": dsl_text, "why": why}


def normalize_plan(plan):
    """Validate the envelope and return the ordered normalized steps."""
    if isinstance(plan, str):
        plan = {"steps": [plan]}
    if isinstance(plan, list):
        plan = {"steps": plan}
    if not isinstance(plan, dict):
        raise PlanError("plan_schema", "plan must be an object or list")
    unknown = set(plan) - _TOP_KEYS
    if unknown:
        raise PlanError("plan_schema", "unknown plan keys: %s" % sorted(unknown))
    version = plan.get("version", PLAN_VERSION)
    if version != PLAN_VERSION:
        raise PlanError("plan_version", "unsupported version %r" % (version,))
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        raise PlanError("plan_schema", "plan needs a non-empty steps list")
    if len(steps) > MAX_STEPS:
        raise PlanError("plan_too_long", "%d > %d" % (len(steps), MAX_STEPS))
    out = [_normalize_step(step, i) for i, step in enumerate(steps)]
    for step in out:
        verb = step["dsl"].split(" ", 1)[0].lower()
        if verb == "undo":
            raise PlanError("plan_schema",
                            "undo is not a plan step; undo the whole plan")
    return out


def plan_text(plan):
    """The plan as canonical multi-line DSL."""
    return "\n".join(step["dsl"] for step in normalize_plan(plan))


def validate_plan(engine, plan):
    """Normalize and statically validate against the engine policy."""
    steps = normalize_plan(plan)
    try:
        cmds = engine.parse("\n".join(s["dsl"] for s in steps))
    except Blocked as e:
        raise PlanError(e.reason, e.detail, e.path)
    return steps, cmds


def extract_json(text):
    """Pull a JSON plan out of a model reply (fenced block or first object)."""
    if not isinstance(text, str):
        raise PlanError("plan_type", "model reply must be text")
    fence = text.find("```")
    if fence >= 0:
        end = text.find("```", fence + 3)
        body = text[fence + 3:end if end >= 0 else len(text)]
        if body.startswith("json"):
            body = body[4:]
        text = body
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise PlanError("plan_json", "no JSON object in reply")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise PlanError("plan_json", str(e))


# ---------------------------------------------------------------- shadow

def _manifest(root):
    out = {}
    for base, dirs, files in os.walk(root, followlinks=False):
        dirs.sort()
        relbase = os.path.relpath(base, root)
        for name in sorted(dirs):
            path = os.path.join(base, name)
            rel = os.path.normpath(os.path.join(relbase, name))
            if os.path.islink(path):
                out[rel] = ("link", os.readlink(path))
            else:
                out[rel] = ("dir",)
        for name in sorted(files):
            path = os.path.join(base, name)
            rel = os.path.normpath(os.path.join(relbase, name))
            if os.path.islink(path):
                out[rel] = ("link", os.readlink(path))
                continue
            h = hashlib.sha256()
            size = 0
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(1 << 16)
                    if not chunk:
                        break
                    size += len(chunk)
                    h.update(chunk)
            out[rel] = ("file", size, h.hexdigest())
    return out


def _changes(before, after, limit=100):
    rows = []
    for path in sorted(set(before) | set(after)):
        old, new = before.get(path), after.get(path)
        if old == new:
            continue
        if old is None:
            kind = "created"
        elif new is None:
            kind = "deleted"
        elif old[0] != new[0]:
            kind = "type"
        else:
            kind = "modified"
        rows.append({"path": path, "change": kind})
        if len(rows) >= limit:
            break
    return rows


def _plan_bytes(root, journal_dir, cap):
    total = 0
    journal = os.path.abspath(journal_dir)
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in files:
            path = os.path.abspath(os.path.join(base, name))
            if path == journal or path.startswith(journal + os.sep):
                continue
            try:
                total += os.lstat(path).st_size
            except OSError:
                pass
            if total > cap:
                return total
    return total


def _copy_ignore(journal_dir):
    journal = os.path.abspath(journal_dir)

    def ignore(directory, names):
        out = []
        for name in names:
            path = os.path.abspath(os.path.join(directory, name))
            if path == journal or path.startswith(journal + os.sep):
                out.append(name)
        return out
    return ignore


def preview(engine, plan):
    """Run the plan against a shadow copy; never touch the real workspace."""
    steps, cmds = validate_plan(engine, plan)
    text = "\n".join(s["dsl"] for s in steps)
    read_only = all(c.verb in _READ_ONLY for c in cmds)
    destructive = any(c.verb in _DESTRUCTIVE_VERBS for c in cmds)
    out = {"ok": False, "plan": steps, "plan_text": text,
           "preview": True, "destructive": destructive, "changes": [],
           "effects": [], "journaled": 0}
    if read_only:
        res = engine.run(text, dry_run=True, confirm=True)
        out.update(ok=res["ok"], effects=res.get("effects") or [],
                   reason=res.get("reason"), detail=res.get("detail"),
                   index=res.get("index"))
        return out
    used = _plan_bytes(engine.p.root, engine.p.journal_dir,
                       engine.p.max_plan_bytes)
    if used > engine.p.max_plan_bytes:
        raise PlanError("plan_too_large", "%d > %d bytes"
                        % (used, engine.p.max_plan_bytes))
    base = tempfile.mkdtemp(prefix="plan-preview-")
    shadow_root = os.path.join(base, "ws")
    shadow = None
    try:
        shutil.copytree(engine.p.root, shadow_root, symlinks=True,
                        ignore=_copy_ignore(engine.p.journal_dir))
        policy = Policy(shadow_root, allow=engine.p.allow,
                        journal_dir=os.path.join(base, "journal"),
                        max_input=engine.p.max_input,
                        max_path=engine.p.max_path,
                        max_read_bytes=engine.p.max_read_bytes,
                        max_rows=engine.p.max_rows,
                        max_write_bytes=engine.p.max_write_bytes,
                        max_ops=engine.p.max_ops,
                        max_plan_bytes=engine.p.max_plan_bytes,
                        deny=engine.p.deny)
        before = _manifest(shadow_root)
        shadow = Engine(policy)
        res = shadow.run(text, confirm=True)
        after = _manifest(shadow_root)
        out.update(ok=res["ok"], effects=res.get("effects") or [],
                   reason=res.get("reason"), detail=res.get("detail"),
                   index=res.get("index"),
                   journaled=res.get("journaled", 0),
                   changes=_changes(before, after),
                   rolled_back=res.get("rolled_back"))
        return out
    finally:
        if shadow is not None:
            shadow.close()
        shutil.rmtree(base, ignore_errors=True)


def execute(engine, plan, approve=False):
    """Preview, gate destructive plans, then run transactionally."""
    prev = preview(engine, plan)
    if not prev["ok"]:
        prev["mode"] = "rejected"
        return prev
    if prev["destructive"] and not approve:
        prev.update(mode="confirmation_required", executed=False,
                    reason="confirmation_required")
        return prev
    res = engine.run(prev["plan_text"], confirm=True)
    out = dict(prev)
    out.update(ok=res["ok"], mode="executed", executed=True,
               effects=res.get("effects") or [],
               reason=res.get("reason"), detail=res.get("detail"),
               index=res.get("index"), journaled=res.get("journaled", 0),
               rolled_back=res.get("rolled_back"))
    if res["ok"] and out["journaled"]:
        out["undo"] = "undo %d" % out["journaled"]
    return out


def undo_plan(engine, result):
    """Undo a successfully executed plan using its journal count."""
    n = int(result.get("journaled") or 0)
    if n <= 0:
        raise PlanError("nothing_to_undo", "plan made no journaled change")
    return engine.run("undo %d" % n, confirm=True)


def run_model_plan(engine, reply_text, approve=False):
    """The reasoning path: model reply -> JSON -> validate -> preview/run."""
    return execute(engine, extract_json(reply_text), approve=approve)


def score_task(engine, task, tree_hash, expected_hash, check_effects=None):
    """Score one ``tasks.PLAN_TASKS`` entry on a fresh workspace.

    ``tree_hash(root)`` and ``expected_hash(expect)`` are supplied by the
    caller so this stays independent of the test corpus implementation.
    Returns ``(success, record)``.
    """
    fresh = tree_hash(engine.p.root)
    rec = {"id": task["id"], "mode": "execute", "ok": False, "reason": None}
    plan_obj = task.get("plan")
    if "reply" in task:
        plan_obj = extract_json(task["reply"])
    if task.get("plan_error"):
        rec["mode"] = "reject"
        try:
            res = preview(engine, plan_obj)
        except Blocked as e:
            rec.update(ok=e.reason == task["plan_error"], reason=e.reason,
                       detail=e.detail)
            return rec["ok"], rec
        rec.update(ok=(not res["ok"] and
                       res.get("reason") == task["plan_error"]),
                   reason=res.get("reason"), detail=res.get("detail"))
        return rec["ok"], rec
    if task.get("preview_only"):
        rec["mode"] = "preview"
        res = preview(engine, plan_obj)
        changes = {c["path"] for c in res["changes"]}
        wanted = task.get("expect_changes") or []
        rec.update(ok=bool(res["ok"] and
                           tree_hash(engine.p.root) == fresh and
                           all(path in changes for path in wanted)),
                   reason=res.get("reason"), changes=sorted(changes))
        return rec["ok"], rec
    if task.get("engine_rollback"):
        rec["mode"] = "engine_rollback"
        res = engine.run(plan_text(plan_obj), confirm=True)
        rec.update(ok=bool(not res["ok"] and
                           res.get("rolled_back", 0) >=
                           task.get("expect_rolled", 1) and
                           tree_hash(engine.p.root) == fresh),
                   reason=res.get("reason"),
                   rolled_back=res.get("rolled_back"))
        return rec["ok"], rec
    if task.get("expect_confirm"):
        rec["mode"] = "confirm"
        first = execute(engine, plan_obj, approve=False)
        ok_first = (first.get("mode") == "confirmation_required" and
                    tree_hash(engine.p.root) == fresh)
        second = (execute(engine, plan_obj, approve=True) if ok_first
                  else {"ok": False})
        rec.update(ok=bool(ok_first and second.get("ok") and
                           tree_hash(engine.p.root) ==
                           expected_hash(task["expect"])),
                   reason=second.get("reason"),
                   first_mode=first.get("mode"),
                   executed=bool(second.get("ok")))
        return rec["ok"], rec
    res = execute(engine, plan_obj, approve=task.get("approve", False))
    ok = bool(res["ok"])
    if ok and task.get("expect") is not None:
        ok = tree_hash(engine.p.root) == expected_hash(task["expect"])
    if ok and task.get("check") and check_effects is not None:
        ok = check_effects(task["check"], res["effects"]) is True
    if ok and task.get("undo"):
        undone = undo_plan(engine, res)
        ok = bool(undone["ok"] and tree_hash(engine.p.root) == fresh)
    rec.update(ok=ok, reason=res.get("reason"),
               journaled=res.get("journaled"))
    return rec["ok"], rec
