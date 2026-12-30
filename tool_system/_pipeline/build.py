"""Journal recording, pipeline construction and validation."""
from core_py.loud import fell_back as _fell_back
import datetime

import json

import os

import re

import sys

JOURNAL_NAME = "pipeline_journal.jsonl"

PIPELINES_DIR = "pipelines"

def _now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")

def journal_path(ctl):
    return os.path.join(getattr(ctl, "data", ".") or ".", JOURNAL_NAME)

def pipelines_dir(ctl):
    return os.path.join(getattr(ctl, "data", ".") or ".", PIPELINES_DIR)

def _recording_on(ctl):
    try:
        settings = ctl._settings_load() or {}
    except Exception:
        _fell_back()
        return False
    return settings.get("rebar_record") is True

def record_entry(ctl, entry):
    """Append one executed-operation entry to the pipeline journal."""
    e = dict(entry)
    e.setdefault("ts", _now_iso())
    try:
        with open(journal_path(ctl), "a") as fh:
            fh.write(json.dumps(e, default=str) + "\n")
    except Exception as exc:
        sys.stderr.write("rebar pipeline journal write failed: %s\n" % exc)
    return e

def load_journal(ctl):
    path = journal_path(ctl)
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception as exc:
                    sys.stderr.write("rebar pipeline journal malformed line: %s\n" % exc)
    return out

def record_hook(ctl):
    """Hook factory: journal every turn while recording is on."""
    from core_py.hooks import BaseHook

    class _Recorder(BaseHook):
        def on_turn_end(self, ctx):
            if not _recording_on(ctl):
                return
            result = ctx.result if isinstance(ctx.result, dict) else {}
            tool = ctx.tool or result.get("tool")
            action = ctx.action or result.get("action")
            if tool is None:
                return
            args = result.get("args") or result.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    _fell_back()
                    args = {}
            if not args and isinstance(result.get("record"), dict):
                rec = result["record"]
                args = {k: v for k, v in rec.items()
                        if k not in ("id", "valid_from", "created")}
            record_entry(ctl, {
                "text": ctx.text,
                "tool": tool,
                "action": action,
                "args": args if isinstance(args, dict) else {},
                "status": result.get("status") or "done",
                "result": str(result.get("value")
                              or result.get("answer") or result.get("text") or "")[:2000],
            })

    return _Recorder()

def _template_args(args, prev_results):
    """Replace arg values found in a previous result with ${stepId}."""
    out = {}
    deps = []
    for k, v in (args or {}).items():
        replaced = v
        if isinstance(v, str) and len(v) >= 4:
            for pid, ptext in prev_results:
                if v in ptext:
                    replaced = v.replace(v, "${%s}" % pid)
                    deps.append(pid)
                    break
        out[k] = replaced
    return out, deps

def build_pipeline(entries, name="recorded"):
    """Compile journal entries into a pipeline dict.

    Steps chain sequentially; a step whose argument value occurs in
    the immediately previous step's result depends on it and carries
    a ${prev} template instead of the frozen copy.
    """
    steps = []
    prev_results = []  # (step_id, result_text) for dependency capture
    executed = [e for e in entries if e.get("tool")]
    for i, e in enumerate(executed):
        sid = "s%d" % (i + 1)
        args, deps = _template_args(e.get("args") or {}, prev_results)
        if not deps and i > 0:
            deps = ["s%d" % i]
        steps.append({"id": sid, "tool": e["tool"],
                      "action": e.get("action"),
                      "args": args, "depends_on": deps,
                      "on_result": "stop"})
        prev_results.append((sid, str(e.get("result") or "")))
    return {"name": name, "version": 1, "steps": steps, "schedule": None}

def _topo_order(steps):
    """Stable topological order; None when the graph has a cycle."""
    steps = list(steps or [])
    if any(not isinstance(s, dict) or not s.get("id") for s in steps):
        return None
    by_id = {s["id"]: s for s in steps}
    done = []
    seen = set()
    temp = set()

    def visit(sid):
        if sid in seen:
            return True
        if sid in temp or sid not in by_id:
            return False
        temp.add(sid)
        deps = by_id[sid].get("depends_on")
        if deps is None:
            deps = []
        if not isinstance(deps, list) or any(
                not isinstance(dep, str) for dep in deps):
            return False          # malformed graph, not a crash
        for dep in deps:
            if not visit(dep):
                return False
        temp.discard(sid)
        seen.add(sid)
        done.append(by_id[sid])
        return True

    for s in steps:
        if not visit(s["id"]):
            return None
    return done

def _step_list(pipeline):
    """(well-formed steps, violations) for a persisted pipeline.

    Pipelines are user-editable files, so anything can be in them. This never
    raises: a non-dict step or a step without an id becomes a violation the
    caller can report, and the rest of the steps stay usable.
    """
    if not isinstance(pipeline, dict):
        return [], ["pipeline must be an object"]
    raw = pipeline.get("steps")
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return [], ["steps must be a list"]
    steps, bad = [], []
    for i, s in enumerate(raw):
        if not isinstance(s, dict):
            bad.append("step %d is not an object: %r" % (i, s))
        elif not isinstance(s.get("id"), str) or not s.get("id"):
            bad.append("step %d has no id" % i)
        else:
            steps.append(s)
    return steps, bad

def _condition_shape_ok(cond, idset=None):
    """A condition is exactly one of result_ok / contains, on a known step."""
    if not isinstance(cond, dict):
        return False
    sid = cond.get("step")
    if not isinstance(sid, str) or not sid:
        return False
    if idset is not None and sid not in idset:
        return False
    keys = set(cond) - {"step"}
    if keys == {"result_ok"}:
        return cond["result_ok"] is True
    if keys == {"contains"}:
        return isinstance(cond["contains"], str)
    return False

def _template_refs(value):
    refs = []
    if isinstance(value, str):
        refs.extend(re.findall(r"\$\{([^}]+)\}", value))
    elif isinstance(value, dict):
        for v in value.values():
            refs.extend(_template_refs(v))
    elif isinstance(value, list):
        for v in value:
            refs.extend(_template_refs(v))
    return refs

def _has_unresolved_template(value):
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, dict):
        return any(_has_unresolved_template(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_unresolved_template(v) for v in value)
    return False

def validate_pipeline(pipeline, specs=None, permitted=None):
    """Structural + dependency + schema + permission validation.

    specs: {tool_name: inner function spec} for required-arg and
    basic type/enum checks. permitted: set of tool names the caller
    may run (from mcp_client.allowed); None skips the policy check.
    """
    violations = []
    steps, bad = _step_list(pipeline)
    violations.extend(bad)
    if not steps and not bad:
        violations.append("pipeline has no steps")
    ids = [s.get("id") for s in steps]
    if len(set(ids)) != len(ids):
        violations.append("duplicate step ids")
    idset = set(ids)
    for s in steps:
        raw_deps = s.get("depends_on")
        if raw_deps is None:
            deps = []
        elif isinstance(raw_deps, list):
            deps = raw_deps
            for dep in deps:
                if not isinstance(dep, str):
                    violations.append("%s: dependency %r is not a step id"
                                      % (s.get("id"), dep))
        else:
            # A persisted file is user-editable: depends_on: 5 used to raise
            # TypeError out of both validation and the runner.
            violations.append("%s: depends_on must be a list" % s.get("id"))
            deps = []
        for dep in deps:
            if isinstance(dep, str) and dep not in idset:
                violations.append("%s: unknown dependency %s" % (s.get("id"), dep))
        retries = s.get("retries", 0)
        if isinstance(retries, bool) or not isinstance(retries, int) \
                or retries < 0 or retries > 3:
            violations.append("%s: retries must be an integer in [0, 3]"
                              % s.get("id"))
        cond = s.get("condition")
        if cond is not None:
            dep_set = {d for d in deps if isinstance(d, str)}
            if not _condition_shape_ok(cond, idset):
                violations.append("%s: malformed condition %r"
                                  % (s.get("id"), cond))
            elif cond.get("step") not in dep_set:
                violations.append("%s: condition step %s is not a dependency"
                                  % (s.get("id"), cond.get("step")))
        raw_args = s.get("args")
        if raw_args is None:
            args = {}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            violations.append("%s: args must be an object" % s.get("id"))
            args = {}
        for ref in _template_refs(args):
            sid = ref.split(".", 1)[0]
            if sid not in idset:
                violations.append("%s: template references unknown step %s"
                                  % (s.get("id"), sid))
            elif sid not in deps:
                violations.append("%s: template references %s without a "
                                  "declared dependency" % (s.get("id"), sid))
        # A tool name is a string. A list/object here is invalid, and using
        # it as a dict/set key raised TypeError out of the HTTP route.
        tool = s.get("tool") if isinstance(s.get("tool"), str) else None
        if not tool:
            violations.append("%s: missing tool" % s.get("id"))
        if permitted is not None and tool not in permitted:
            violations.append("%s: tool %s not permitted"
                              % (s.get("id"), s.get("tool")))
        if specs and tool in specs:
            spec = specs[tool]
            # host specs are OpenAI-shaped ({"function": {...}}), while a
            # caller may hand the inner function object; accept both or the
            # required-arg and type checks silently do nothing.
            params = _inner_parameters(spec) or {}
            # Required fields describe a write: a query or a delete does not
            # have to carry every field the tool can create.
            if s.get("action") in (None, "create"):
                for req in params.get("required") or []:
                    if req not in args:
                        violations.append("%s: missing required arg %s"
                                          % (s.get("id"), req))
            props = params.get("properties") or {}
            for k, v in args.items():
                ps = props.get(k)
                if not isinstance(ps, dict) or "${" in str(v):
                    continue
                t = ps.get("type")
                ok = {"string": isinstance(v, str),
                      "integer": isinstance(v, int) and not isinstance(v, bool),
                      "number": isinstance(v, (int, float)) and not isinstance(v, bool),
                      "boolean": isinstance(v, bool),
                      "array": isinstance(v, list),
                      "object": isinstance(v, dict)}.get(t, True)
                if t and not ok:
                    violations.append("%s.%s: expected %s" % (s.get("id"), k, t))
                enum = ps.get("enum")
                if enum is not None and v not in enum:
                    violations.append("%s.%s: not in enum" % (s.get("id"), k))
        on_fail = s.get("on_failure")
        if on_fail is not None:
            if isinstance(on_fail, dict):
                comp_steps = [on_fail]
            elif isinstance(on_fail, list) and len(on_fail) > 0:
                comp_steps = on_fail
            else:
                violations.append(
                    "%s: on_failure must be a step object or non-empty list"
                    % s.get("id"))
                comp_steps = []
            for ci, cs in enumerate(comp_steps):
                if not isinstance(cs, dict):
                    violations.append(
                        "%s: on_failure[%d] must be a step object"
                        % (s.get("id"), ci))
                    continue
                ctool = cs.get("tool")
                if not isinstance(ctool, str) or not ctool:
                    violations.append(
                        "%s: on_failure[%d] missing or invalid tool"
                        % (s.get("id"), ci))
                elif permitted is not None and ctool not in permitted:
                    violations.append(
                        "%s: on_failure[%d] tool %s not permitted"
                        % (s.get("id"), ci, ctool))
                cargs = cs.get("args")
                if cargs is not None and not isinstance(cargs, dict):
                    violations.append(
                        "%s: on_failure[%d] args must be an object"
                        % (s.get("id"), ci))
                elif isinstance(cargs, dict):
                    for ref in _template_refs(cargs):
                        ref_sid = ref.split(".", 1)[0]
                        if ref_sid != "error" and ref_sid not in idset:
                            violations.append(
                                "%s: on_failure[%d] template references unknown step %s"
                                % (s.get("id"), ci, ref_sid))
    # a missing dependency makes the topological order fail for the same
    # reason a cycle does; reporting both would tell a person to look for a
    # cycle in a pipeline that has none
    if (_topo_order(steps) is None
            and not any("unknown dependency" in v for v in violations)):
        violations.append("dependency cycle")
    return {"valid": not violations, "violations": violations}

_EXACT_TEMPLATE = re.compile(r"^\$\{([^}]+)\}$")

_MISSING = object()

def _dig(value, path):
    """A dotted field path into a JSON value, or _MISSING."""
    for part in str(path).split("."):
        if isinstance(value, dict):
            if part not in value:
                return _MISSING
            value = value[part]
        elif isinstance(value, list) and part.isdigit():
            idx = int(part)
            if idx >= len(value):
                return _MISSING
            value = value[idx]
        else:
            return _MISSING
    return value

def _resolve_ref(ref, results):
    """One template reference's value, or its original text when unknown."""
    if "." in ref:
        sid, field = ref.split(".", 1)
        raw = results.get(sid, "")
        try:
            parsed = json.loads(raw)
            got = _dig(parsed, field)
            if got is not _MISSING:
                return got
        except Exception:
            _fell_back()
            pass
        return raw
    if ref in results:
        return results[ref]
    return "${%s}" % ref

def _coerce_param(value, schema):
    """Give a whole-template value the type the target parameter declares.

    Step results are text, so `${s1}` used to arrive as the string "6" even
    when s1 produced a number for an integer field. Tools that validate their
    arguments then rejected a pipeline that chained two steps correctly. The
    schema is the only place that knows whether "6" means the number or the
    text, so coercion happens here and only for a value that is exactly one
    template: interpolated text keeps its string type.
    """
    if not isinstance(schema, dict) or not isinstance(value, str):
        return value
    typ = schema.get("type")
    enum = schema.get("enum")
    if typ in (None, "string"):
        if enum is not None and value not in enum:
            for option in enum:
                if str(option) == value:
                    return option
        return value
    try:
        parsed = json.loads(value)
    except Exception:
        _fell_back()
        parsed = None
    ok = {
        "integer": isinstance(parsed, int) and not isinstance(parsed, bool),
        "number": isinstance(parsed, (int, float))
        and not isinstance(parsed, bool),
        "boolean": isinstance(parsed, bool),
        "array": isinstance(parsed, list),
        "object": isinstance(parsed, dict),
    }.get(typ, False)
    if ok:
        return parsed
    if typ in ("integer", "number"):
        try:
            num = float(value)
            if typ == "number" or num.is_integer():
                return int(num) if typ == "integer" or num.is_integer() else num
        except (TypeError, ValueError):
            pass
    return value

def _inner_parameters(spec):
    """A tool spec's parameters, for both the inner and OpenAI-shaped form."""
    if not isinstance(spec, dict):
        return None
    fn = spec.get("function") if isinstance(spec.get("function"), dict) else spec
    params = fn.get("parameters")
    return params if isinstance(params, dict) else None
