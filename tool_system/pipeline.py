#!/usr/bin/env python3
"""Pipeline recording, editing, validation, execution, scheduling.

Roadmap Phase 5. A pipeline is a typed, ordered list of steps
{tool, action, args, depends_on, condition?, retries?} compiled
from the turn journal: with recording on (settings
`rebar_record: true`), every executed turn appends one journal
entry through a hook. Argument values that came from a previous
step's result are captured as ${stepId} templates at build time
(data dependencies), never as frozen copies.

Execution is sequential with stop-on-failure: host-routed steps
execute in-process via the Phase 4 host; harness steps pause the run with
an awaiting_harness call the caller executes and feeds back through
`results`. Scheduling is daily/weekly/interval/cron (next-run computed, due
checked by the proactive tick).
"""
import datetime
import html
import json
import os
import re
import sys
import tempfile
import threading

try:                     # POSIX only; the lock degrades to no lock there
    import fcntl
except ImportError:      # pragma: no cover - non-POSIX host
    fcntl = None
import contextlib

import run_ledger
import step_guard as sg
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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
                              or result.get("answer") or "")[:2000],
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
        for dep in by_id[sid].get("depends_on") or []:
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
        for dep in s.get("depends_on") or []:
            if dep not in idset:
                violations.append("%s: unknown dependency %s" % (s.get("id"), dep))
        retries = s.get("retries", 0)
        if isinstance(retries, bool) or not isinstance(retries, int) \
                or retries < 0 or retries > 3:
            violations.append("%s: retries must be an integer in [0, 3]"
                              % s.get("id"))
        cond = s.get("condition")
        if cond is not None:
            deps = set(s.get("depends_on") or [])
            if not _condition_shape_ok(cond, idset):
                violations.append("%s: malformed condition %r"
                                  % (s.get("id"), cond))
            elif cond.get("step") not in deps:
                violations.append("%s: condition step %s is not a dependency"
                                  % (s.get("id"), cond.get("step")))
        for ref in _template_refs(s.get("args") or {}):
            sid = ref.split(".", 1)[0]
            if sid not in idset:
                violations.append("%s: template references unknown step %s"
                                  % (s.get("id"), sid))
            elif sid not in (s.get("depends_on") or []):
                violations.append("%s: template references %s without a "
                                  "declared dependency" % (s.get("id"), sid))
        if not s.get("tool"):
            violations.append("%s: missing tool" % s.get("id"))
        if permitted is not None and s.get("tool") not in permitted:
            violations.append("%s: tool %s not permitted"
                              % (s.get("id"), s.get("tool")))
        if specs and s.get("tool") in specs:
            spec = specs[s["tool"]]
            # host specs are OpenAI-shaped ({"function": {...}}), while a
            # caller may hand the inner function object; accept both or the
            # required-arg and type checks silently do nothing.
            params = _inner_parameters(spec) or {}
            args = s.get("args") or {}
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


def _substitute(value, results, schema=None):
    """Fill `${step}` templates from results, honouring the parameter schema.

    `schema` is the JSON schema of the value being filled (a step's arguments
    object, or one of its properties), used only to type a whole-template
    value; nested interpolation is always textual.
    """
    if isinstance(value, str) and "${" in value:
        exact = _EXACT_TEMPLATE.match(value)
        if exact:
            return _coerce_param(_resolve_ref(exact.group(1), results), schema)

        def repl(m):
            got = _resolve_ref(m.group(1), results)
            return got if isinstance(got, str) else json.dumps(got)

        return re.sub(r"\$\{([^}]+)\}", repl, value)
    if isinstance(value, dict):
        props = (schema or {}).get("properties") or {}
        return {k: _substitute(v, results, props.get(k)
                               if isinstance(props, dict) else None)
                for k, v in value.items()}
    if isinstance(value, list):
        items = (schema or {}).get("items")
        return [_substitute(v, results, items) for v in value]
    return value


def _condition_ok(cond, results):
    if not cond:
        return True
    if not _condition_shape_ok(cond):
        return False  # malformed conditions fail closed, never open
    sid = cond.get("step")
    if cond.get("result_ok") is True:
        return bool(results.get(sid))
    return str(cond["contains"]) in str(results.get(sid, ""))


def _execute_record_step(ctl, step, args):
    """Execute one record-tool step locally when no MCP host owns it.

    Proactive pipelines are compiled from record-tool turns, so their steps
    name record tools (`shopping`/`create`, etc.) rather than harness MCP
    functions. Without this bridge an approved proactive pipeline failed with
    "unknown or unrouted tool" in act mode. Access policy is still enforced by
    `_authorize`/`do_create` at execution time.
    """
    if not isinstance(getattr(ctl, "tools", None), dict):
        return None
    tool = step.get("tool")
    action = step.get("action")
    if tool not in ctl.tools:
        return None
    t = ctl.tools[tool]
    if action not in (t.get("actions") or []):
        return {"role": "tool", "isError": True,
                "content": "action %s is not allowed for %s" % (action, tool)}
    fields = t.get("fields") or {}
    try:
        if action == "create":
            ctl._authorize(tool, "create")
            values = {k: v for k, v in (args or {}).items() if k in fields}
            rec = ctl.do_create(tool, values)
            content = json.dumps({"status": "done", "record": rec}, default=str)
        elif action == "query":
            ctl._authorize(tool, "query")
            rows = ctl._read(tool)
            filters = {k: v for k, v in (args or {}).items() if k in fields}
            if filters:
                rows = [r for r in rows if all(
                    str(r.get(k, "")).lower() == str(v).lower()
                    for k, v in filters.items())]
            content = json.dumps({"status": "done", "records": rows,
                                  "count": len(rows)}, default=str)
        elif action in ("edit", "delete"):
            ctl._authorize(tool, action)
            target = (args or {}).get("id") or (args or {}).get("record_id")
            rows = ctl._read(tool)
            rec = next((r for r in rows
                        if target is not None and str(r.get("id")) == str(target)),
                       None)
            if rec is None:
                return {"role": "tool", "isError": True,
                        "content": "no target record id for %s %s" % (tool, action)}
            if action == "edit":
                changes = {k: v for k, v in (args or {}).items() if k in fields}
                updated = ctl.do_edit(tool, rec, changes)
                content = json.dumps({"status": "done", "record": updated},
                                     default=str)
            else:
                ctl.do_delete(tool, rec)
                content = json.dumps({"status": "done", "deleted": rec},
                                     default=str)
        else:
            return None
    except Exception as exc:
        return {"role": "tool", "isError": True, "content": "Error: %s" % exc}
    return {"role": "tool", "content": content}


_ledger_failure = sg.ledger_failure


def _param_schema(ctl, specs, tool):
    """The JSON schema of one tool's arguments, from the caller or the host."""
    spec = (specs or {}).get(tool) if isinstance(specs, dict) else None
    params = _inner_parameters(spec)
    if not isinstance(params, dict):
        try:
            import mcp_client as mc
            host = mc._host_for(ctl)
            params = _inner_parameters(
                (getattr(host, "specs", {}) or {}).get(tool))
        except Exception:
            params = None
    return params if isinstance(params, dict) else {}


def _inner_parameters(spec):
    """A tool spec's parameters, for both the inner and OpenAI-shaped form."""
    if not isinstance(spec, dict):
        return None
    fn = spec.get("function") if isinstance(spec.get("function"), dict) else spec
    params = fn.get("parameters")
    return params if isinstance(params, dict) else None


def run_pipeline(ctl, pipeline, specs=None, results=None, gate=None,
                 key=None, resume=True, approved=None):
    if gate is not None and key and resume \
            and hasattr(gate, "run_lock"):
        with gate.run_lock():
            return _run_pipeline_body(
                ctl, pipeline, specs=specs, results=results, gate=gate,
                key=key, resume=resume, approved=approved)
    return _run_pipeline_body(
        ctl, pipeline, specs=specs, results=results, gate=gate, key=key,
        resume=resume, approved=approved)


def _run_pipeline_body(ctl, pipeline, specs=None, results=None, gate=None,
                       key=None, resume=True, approved=None):
    """Execute steps in dependency order.

    Host-routed steps execute in-process; harness steps pause with
    awaiting_harness + the pending call (feed its result back via
    `results` to resume). Returns {status, results, ...}.

    With a `gate` (run_ledger.RunGate) the run is exactly-once for `key`: the
    steps already recorded are skipped on a resume, a finished slot is
    reported as skipped, and each step is checkpointed after it ran.

    `approved` satisfies steps carrying `confirm: true` (True for all, or an
    iterable of step ids). An unapproved step stops the run before it mutates,
    with status `awaiting_approval` and the call it would make.
    """
    import mcp_client as mc
    import mcp_plan as mp
    specs = specs or {}
    results = dict(results or {})
    persisted = set()
    intents = {}
    run_id = None
    if gate is not None and resume and key:
        try:
            state, run_id, stored = gate.begin(key)
        except run_ledger.LedgerUnavailable as exc:
            return _ledger_failure(exc, "begin", results, "not_started")
        if state == "done":
            return {"status": "skipped", "reason": "already ran",
                    "run_id": run_id, "results": stored}
        if state == "resuming":
            # a run interrupted before its state save resumes here, and the
            # steps it already recorded are not applied twice
            stored = {k: v for k, v in (stored or {}).items()
                      if isinstance(v, str)}
            persisted = set(stored)
            for sid, text in stored.items():
                results.setdefault(sid, text)
            intents = dict(getattr(gate, "intents", {}) or {})
    steps, bad = _step_list(pipeline)
    if bad:
        return {"status": "failed", "reason": "; ".join(bad),
                "results": results}
    order = _topo_order(steps)
    if order is None:
        missing = sorted({dep for step in steps
                          for dep in step.get("depends_on") or []
                          if dep not in {s.get("id") for s in steps}})
        reason = ("unknown dependency %s" % ", ".join(missing) if missing
                  else "dependency cycle")
        return {"status": "failed", "reason": reason, "results": results}
    if not order:
        # an empty pipeline is invalid; reporting "done" made an unrun
        # pipeline look like a successful one
        if gate is not None and run_id:
            try:
                gate.abandon(run_id)
            except run_ledger.LedgerUnavailable as exc:
                return _ledger_failure(exc, "abandon", results,
                                       "not_started")
        return {"status": "failed", "reason": "pipeline has no steps",
                "results": results}
    skipped = []
    for step in order:
        sid = step["id"]
        if sid in results:
            continue
        if not _condition_ok(step.get("condition"), results):
            skipped.append(sid)
            results[sid] = ""
            continue
        tool = step.get("tool")
        args = _substitute(step.get("args") or {}, results,
                           _param_schema(ctl, specs, tool))
        if _has_unresolved_template(args):
            return {"status": "failed", "failed_step": sid,
                    "reason": "unresolved template in args for step %s" % sid,
                    "results": results, "skipped": skipped}
        if not isinstance(tool, str) or not tool:
            # a directly persisted file can lack the tool validation catches;
            # failing with a sentence beats a KeyError that looks like a crash
            return {"status": "failed", "failed_step": sid,
                    "reason": "step %s has no tool" % sid,
                    "results": results, "skipped": skipped}
        call = {"id": "pipe_%s" % sid, "type": "function",
                "function": {"name": tool,
                             "arguments": json.dumps(args, default=str)}}
        if step.get("confirm") and not (
                approved is True or sid in (approved or ())):
            # a destructive step that asked to be confirmed stops before the
            # intent is written: nothing mutates until a caller approves it
            return {"status": "awaiting_approval", "pending": sid,
                    "tool": tool, "action": step.get("action"), "args": args,
                    "call": call["function"], "results": results,
                    "skipped": skipped}
        # A durable intent with no result means the mutation may have landed:
        # decide from the write path's evidence, never from elapsed time.
        outcome = sg.guard_step(ctl, gate, run_id, step, args, persisted,
                                intents, results, skipped)
        if outcome is sg.RECONCILED:
            continue
        if outcome is not None:
            return outcome
        spec = specs.get(tool)
        executed = mc._host_execute(ctl, call)
        if executed is None:
            executed = _execute_record_step(ctl, step, args)
        if executed is None:
            if spec is None:
                return {"status": "failed",
                        "reason": "unknown or unrouted tool %s" % tool,
                        "results": results, "failed_step": sid}
            return {"status": "awaiting_harness", "pending": sid,
                    "call": call["function"], "results": results,
                    "skipped": skipped}
        attempts = 0
        _r = step.get("retries") or 0
        retries = _r if isinstance(_r, int) and not isinstance(_r, bool) \
            and 0 <= _r <= 3 else 0
        while mp._result_failed(executed) and attempts < retries:
            attempts += 1
            _next = mc._host_execute(ctl, call)
            if _next is None:
                # a record-tool step has no harness owner: retry through the
                # same bridge that produced the first result, or the retry
                # "succeeds" by executing nothing and the failure is lost
                _next = _execute_record_step(ctl, step, args)
            if json.dumps(_next, sort_keys=True, default=str) == \
                    json.dumps(executed, sort_keys=True, default=str):
                break  # identical failure: retrying cannot change it
            executed = _next
        if mp._result_failed(executed):
            err_text = mc._result_text(executed)[:500]
            failure = {"status": "failed", "failed_step": sid,
                       "error": err_text,
                       "attempts": attempts + 1,
                       "results": results, "skipped": skipped}
            on_fail = step.get("on_failure")
            if on_fail:
                comp_list = [on_fail] if isinstance(on_fail, dict) else (
                    on_fail if isinstance(on_fail, list) else [])
                comp_results = dict(results)
                comp_results["error"] = err_text
                compensations = []
                for ci, comp_step in enumerate(comp_list):
                    if not isinstance(comp_step, dict):
                        continue
                    comp_tool = comp_step.get("tool")
                    if not isinstance(comp_tool, str) or not comp_tool:
                        compensations.append({"index": ci, "status": "failed",
                                              "error": "missing tool"})
                        continue
                    comp_args = _substitute(
                        comp_step.get("args") or {}, comp_results,
                        _param_schema(ctl, specs, comp_tool))
                    if _has_unresolved_template(comp_args):
                        comp_outcome = {"tool": comp_tool, "status": "failed",
                                        "error": "unresolved template in args",
                                        "args": comp_args}
                    else:
                        comp_call = {
                            "id": "pipe_%s_comp_%d" % (sid, ci),
                            "type": "function",
                            "function": {"name": comp_tool,
                                         "arguments": json.dumps(comp_args, default=str)},
                        }
                        try:
                            comp_exec = mc._host_execute(ctl, comp_call)
                            if comp_exec is None:
                                comp_exec = _execute_record_step(ctl, comp_step, comp_args)
                            if comp_exec is None:
                                comp_outcome = {"tool": comp_tool, "status": "unrouted",
                                                "args": comp_args}
                            elif mp._result_failed(comp_exec):
                                comp_outcome = {"tool": comp_tool, "status": "failed",
                                                "error": mc._result_text(comp_exec)[:500],
                                                "args": comp_args}
                            else:
                                comp_outcome = {"tool": comp_tool, "status": "done",
                                                "result": mc._result_text(comp_exec)[:500],
                                                "args": comp_args}
                        except Exception as exc:
                            comp_outcome = {"tool": comp_tool, "status": "failed",
                                            "error": str(exc)[:500],
                                            "args": comp_args}
                    compensations.append(comp_outcome)
                    record_entry(ctl, {
                        "tool": comp_tool,
                        "action": comp_step.get("action"),
                        "args": comp_args,
                        "status": comp_outcome["status"],
                        "result": comp_outcome.get("result") or comp_outcome.get("error", ""),
                        "pipeline": pipeline.get("name"),
                        "compensation_for": sid,
                    })
                failure["compensation"] = compensations
            return failure
        text = mc._result_text(executed)
        results[sid] = text
        if gate is not None and run_id and sid not in persisted:
            # fsynced before the next mutation: a crash now loses nothing
            try:
                gate.checkpoint(run_id, sid, text)
            except run_ledger.LedgerUnavailable as exc:
                # the step ran but is not durable: stop here rather than
                # apply more effects that a retry would apply again
                return _ledger_failure(exc, "checkpoint", results,
                                       "partially", step=sid,
                                       skipped=skipped)
            persisted.add(sid)
        record_entry(ctl, {"tool": tool,
                           "action": step.get("action"), "args": args,
                           "status": "done", "result": text[:2000],
                           "pipeline": pipeline.get("name")})
    if gate is not None and run_id:
        try:
            gate.finish(run_id, "done")
        except run_ledger.LedgerUnavailable as exc:
            return _ledger_failure(exc, "finish", results, "fully",
                                   skipped=skipped)
    return {"status": "done", "results": results, "skipped": skipped,
            "run_id": run_id}


HISTORY_DIR = ".history"
HISTORY_KEEP = 20
_NAME_BAD = re.compile(r"[^A-Za-z0-9._-]+")
_PIPELINES_RLOCK = threading.RLock()
_PIPELINES_DEPTH = threading.local()


def pipeline_name(name, strict=False):
    """A safe file name for a pipeline.

    Creation sanitises (a person typing "Daily digest!" gets daily-digest),
    while loading is strict: a stored name containing a separator is either a
    mistake or an attempt to read outside the pipelines directory, and both
    deserve a sentence rather than a silent rename.
    """
    raw = str(name or "").strip()
    if not raw:
        raw = "pipeline"
    if strict:
        if raw in (".", "..") or "/" in raw or "\\" in raw or "\x00" in raw:
            raise ValueError("invalid pipeline name %r" % (name,))
        return raw
    cleaned = _NAME_BAD.sub("-", raw).strip("-.")
    if not cleaned or cleaned in (".", ".."):
        cleaned = "pipeline"
    return cleaned[:80]


def _pipeline_path(ctl, name, strict=False):
    return os.path.join(pipelines_dir(ctl),
                        "%s.yaml" % pipeline_name(name, strict))


@contextlib.contextmanager
def _pipelines_lock(ctl):
    """Serialise create/update/delete of pipeline files across processes."""
    with _PIPELINES_RLOCK:
        depth = getattr(_PIPELINES_DEPTH, "depth", 0)
        if depth:
            # a caller that already holds the lock (update -> save) must not
            # open a second flock: the same process would wait on itself
            _PIPELINES_DEPTH.depth = depth + 1
            try:
                yield
            finally:
                _PIPELINES_DEPTH.depth -= 1
            return
        d = pipelines_dir(ctl)
        os.makedirs(d, exist_ok=True)
        fh = open(os.path.join(d, ".lock"), "a+")
        locked = False
        try:
            if fcntl is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                    locked = True
                except Exception as exc:
                    sys.stderr.write(
                        "rebar: pipeline lock unavailable (%s)\n" % exc)
            _PIPELINES_DEPTH.depth = 1
            yield
        finally:
            _PIPELINES_DEPTH.depth = 0
            if locked:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
            fh.close()


def _write_atomic(path, text):
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".pipe-", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _dump_pipeline(pipeline):
    try:
        import yaml
        return yaml.dump(pipeline, sort_keys=False)
    except ImportError:
        return json.dumps(pipeline, indent=1)


def _history_dir(ctl):
    return os.path.join(pipelines_dir(ctl), HISTORY_DIR)


def _backup_pipeline(ctl, name, path):
    """Keep the previous version before an overwrite or a delete."""
    if not os.path.exists(path):
        return None
    version = "v?"
    try:
        with open(path) as fh:
            old = fh.read()
        try:
            import yaml
            parsed = yaml.safe_load(old)
        except ImportError:
            parsed = json.loads(old)
        if isinstance(parsed, dict) and parsed.get("version") is not None:
            version = "v%s" % parsed["version"]
    except Exception:
        pass
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y%m%dT%H%M%S%f")
    target = os.path.join(_history_dir(ctl),
                          "%s.%s.%s.yaml" % (name, version, stamp))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(path, "rb") as src, open(target, "wb") as dst:
        dst.write(src.read())
    _prune_history(ctl, name)
    return target


def _prune_history(ctl, name):
    d = _history_dir(ctl)
    try:
        mine = sorted(f for f in os.listdir(d)
                      if f.startswith(name + ".") and f.endswith(".yaml"))
    except OSError:
        return
    for old in mine[:-HISTORY_KEEP]:
        try:
            os.unlink(os.path.join(d, old))
        except OSError:
            pass


def save_pipeline(ctl, pipeline, name=None):
    """Write one pipeline atomically, keeping the version it replaces."""
    if not isinstance(pipeline, dict):
        raise ValueError("pipeline must be an object")
    name = pipeline_name(name or pipeline.get("name") or "pipeline")
    pipeline = dict(pipeline)
    pipeline["name"] = name
    with _pipelines_lock(ctl):
        path = _pipeline_path(ctl, name)
        _backup_pipeline(ctl, name, path)
        _write_atomic(path, _dump_pipeline(pipeline))
    return path


def load_pipeline(ctl, name):
    path = _pipeline_path(ctl, name, strict=True)
    if not os.path.exists(path):
        raise FileNotFoundError("pipeline %r not found" % (name,))
    with open(path) as fh:
        text = fh.read()
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("pipeline file %r is not an object" % (name,))
    return data


def list_pipelines(ctl):
    d = pipelines_dir(ctl)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d)
                  if f.endswith(".yaml") and os.path.isfile(os.path.join(d, f)))


def pipeline_history(ctl, name):
    """Saved versions of one pipeline, newest last (a delete keeps them)."""
    d = _history_dir(ctl)
    name = pipeline_name(name, strict=True)
    try:
        return sorted(os.path.join(d, f) for f in os.listdir(d)
                      if f.startswith(name + ".") and f.endswith(".yaml"))
    except OSError:
        return []


def delete_pipeline(ctl, name, hard=False):
    """Remove a pipeline file; by default its history is kept."""
    with _pipelines_lock(ctl):
        path = _pipeline_path(ctl, name, strict=True)
        if not os.path.exists(path):
            return False
        if hard:
            os.unlink(path)
            for old in pipeline_history(ctl, name):
                try:
                    os.unlink(old)
                except OSError:
                    pass
        else:
            _backup_pipeline(ctl, pipeline_name(name, strict=True), path)
            os.unlink(path)
    return True


def duplicate_pipeline(ctl, name, new_name=None):
    """Copy one pipeline under a new name, as a fresh version 1."""
    with _pipelines_lock(ctl):
        pipe = load_pipeline(ctl, name)
        target = pipeline_name(new_name or ("%s-copy" % pipeline_name(name)))
        if os.path.exists(_pipeline_path(ctl, target)):
            raise ValueError("pipeline %r already exists" % target)
        copy = json.loads(json.dumps(pipe, default=str))
        copy["name"] = target
        copy["version"] = 1
        path = save_pipeline(ctl, copy, target)
    return {"name": target, "pipeline": copy, "path": path}


def update_pipeline(ctl, name, changes, bump=True):
    """Merge top-level changes into a pipeline and save the new version."""
    with _pipelines_lock(ctl):
        pipe = load_pipeline(ctl, name)
        if not isinstance(changes, dict):
            raise ValueError("changes must be an object")
        pipe.update(changes)
        if bump:
            try:
                pipe["version"] = int(pipe.get("version") or 1) + 1
            except (TypeError, ValueError):
                pipe["version"] = 1
        path = save_pipeline(ctl, pipe, name)
    return {"pipeline": pipe, "path": path}


def set_pipeline_schedule(ctl, name, schedule):
    """Validate and attach a schedule (None clears it)."""
    schedule = normalize_schedule(schedule) if schedule is not None else None
    problems = validate_schedule(schedule)
    if problems:
        raise ValueError("; ".join(problems))
    return update_pipeline(ctl, name, {"schedule": schedule})


# --- editor operations (pure transforms over the pipeline dict) ---

def add_step(pipeline, step, index=None):
    steps = pipeline.setdefault("steps", [])
    step = dict(step)
    if not step.get("id"):
        n = len(steps) + 1
        existing = {s.get("id") for s in steps}
        while "s%d" % n in existing:
            n += 1
        step["id"] = "s%d" % n
    if index is None:
        steps.append(step)
    else:
        steps.insert(index, step)
    return pipeline


def remove_step(pipeline, step_id):
    pipeline["steps"] = [s for s in pipeline.get("steps") or []
                         if s.get("id") != step_id]
    for s in pipeline["steps"]:
        if step_id in (s.get("depends_on") or []):
            s["depends_on"] = [d for d in s["depends_on"] if d != step_id]
    return pipeline


def move_step(pipeline, step_id, new_index):
    steps = pipeline.get("steps") or []
    for i, s in enumerate(steps):
        if s.get("id") == step_id:
            step = steps.pop(i)
            steps.insert(max(0, min(new_index, len(steps))), step)
            break
    return pipeline


def update_step(pipeline, step_id, **fields):
    for s in pipeline.get("steps") or []:
        if s.get("id") == step_id:
            s.update(fields)
            break
    return pipeline


def render_editor_html(pipeline):
    """Static editor surface: ordered step rows with tool/args.

    A host GUI wires the move/remove/update controls to the editor
    operations above; this rendering is the model-independent view.
    """
    rows = []
    for i, s in enumerate(pipeline.get("steps") or [], 1):
        args = html.escape(json.dumps(s.get("args") or {}, default=str))
        rows.append(
            '<li data-step-id="%s"><span class="pos">%d</span> '
            '<span class="tool">%s</span> <span class="action">%s</span>'
            '<code>%s</code></li>'
            % (html.escape(str(s.get("id"))), i,
               html.escape(str(s.get("tool"))),
               html.escape(str(s.get("action") or "")), args))
    return ('<ol class="pipeline" data-name="%s">%s</ol>'
            % (html.escape(str(pipeline.get("name") or "")), "".join(rows)))


# --- scheduling ---

def _parse_field(expr, lo, hi):
    """One cron field as the set of values it names.

    Raises ValueError on anything malformed: a persisted pipeline can carry
    any string, and a caller must be able to tell "no values" from "cannot
    parse" so it can abstain instead of crashing the tick.
    """
    out = set()
    wildcard = "*" in str(expr).split(",")
    for part in str(expr).split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if "/" in part:
            part, step_s = part.split("/", 1)
            try:
                step = int(step_s)
            except (TypeError, ValueError):
                raise ValueError("bad cron step %r" % step_s)
            if step < 1:
                raise ValueError("bad cron step %r" % step_s)
        try:
            if part == "*":
                start, end = lo, hi
            elif "-" in part:
                a, b = part.split("-", 1)
                start, end = int(a), int(b)
            else:
                start = end = int(part)
        except (TypeError, ValueError):
            raise ValueError("bad cron field %r" % expr)
        # Clamp before building the range: "1-999999999" is malformed input,
        # not a reason to allocate a billion-element set.
        if end < lo or start > hi:
            continue
        out.update(range(max(start, lo), min(end, hi) + 1, step))
    # cron gives the day-of-month and day-of-week fields special semantics that
    # need to know whether a field was "*"-anchored ("*/2" is restricted)
    return _CronSet(out, wildcard)


class _CronSet(set):
    """A cron field's values, plus whether it used a bare "*" wildcard."""

    def __init__(self, values, wildcard):
        super().__init__(values)
        self.wildcard = wildcard


def _cron_fields(expr):
    """The five parsed field sets, or None when the expression is malformed."""
    fields = str(expr or "").split()
    if len(fields) != 5:
        return None
    try:
        parsed = (_parse_field(fields[0], 0, 59),
                  _parse_field(fields[1], 0, 23),
                  _parse_field(fields[2], 1, 31),
                  _parse_field(fields[3], 1, 12),
                  _parse_field(fields[4], 0, 7))
    except (TypeError, ValueError):
        return None
    if any(not p for p in parsed):
        return None
    return parsed


def _valid_zone(name):
    try:
        ZoneInfo(str(name))
        return True
    except (ZoneInfoNotFoundError, TypeError, ValueError):
        return False


def local_zone_name():
    """The owner's IANA zone: REBAR_TZ, TZ, then the server's local zone."""
    for name in (os.environ.get("REBAR_TZ"), os.environ.get("TZ")):
        if name and _valid_zone(name):
            return name
    try:
        with open("/etc/timezone") as fh:
            name = fh.read().strip()
        if name and _valid_zone(name):
            return name
    except OSError:
        pass
    try:
        link = os.path.realpath("/etc/localtime")
        marker = "/zoneinfo/"
        if marker in link:
            name = link.split(marker, 1)[1]
            if _valid_zone(name):
                return name
    except OSError:
        pass
    tz = datetime.datetime.now().astimezone().tzinfo
    key = getattr(tz, "key", None)
    return key if key and _valid_zone(key) else "UTC"


def schedule_zone(schedule):
    """The schedule's ZoneInfo, or None when its zone name is unknown."""
    name = (schedule or {}).get("timezone") or (schedule or {}).get("tz") \
        or local_zone_name()
    try:
        return ZoneInfo(str(name))
    except (ZoneInfoNotFoundError, TypeError, ValueError):
        return None


def normalize_schedule(schedule, default_zone=None):
    """Persist the resolved IANA zone on a schedule, keeping its wall time."""
    if not isinstance(schedule, dict):
        return schedule
    out = dict(schedule)
    name = out.get("timezone") or out.get("tz") or default_zone \
        or local_zone_name()
    out.pop("tz", None)
    out["timezone"] = str(name)
    return out


def _resolve_local(naive, zone):
    """UTC instant for a wall time, or None when a DST gap skipped it.

    A DST overlap is ambiguous. fold=0 is the first occurrence, and returning
    only that occurrence makes an overlapped schedule fire once, not twice.
    """
    aware = naive.replace(tzinfo=zone, fold=0)
    roundtrip = aware.astimezone(datetime.timezone.utc).astimezone(zone)
    if roundtrip.replace(tzinfo=None) != naive:
        return None
    return aware.astimezone(datetime.timezone.utc)


def _next_wall(after, zone, hh, mm, weekday=None):
    """Next matching wall time in `zone`, strictly after `after`."""
    day = after.astimezone(zone).date()
    step = 1
    if weekday is not None:
        day += datetime.timedelta(days=(weekday - day.weekday()) % 7)
        step = 7
    for _ in range(370 // step + 1):
        naive = datetime.datetime.combine(day, datetime.time(hh, mm))
        cand = _resolve_local(naive, zone)
        if cand is not None and cand > after:
            return cand
        day += datetime.timedelta(days=step)
    return None


def _cron_next(expr, after, zone):
    parsed = _cron_fields(expr)
    if parsed is None or not isinstance(after, datetime.datetime):
        return None
    fields = str(expr).split()
    minutes = sorted(parsed[0])
    hours = sorted(parsed[1])
    doms = parsed[2]
    months = parsed[3]
    dows = parsed[4]  # 0 and 7 both Sunday
    dows = _CronSet({0 if d == 7 else d for d in dows}, dows.wildcard)
    day = after.astimezone(zone).date()
    # Four calendar years covers a leap day (Feb 29 is reachable only every
    # four years), so an accepted expression is not silently never-due.
    for _offset in range(1461):
        py_wd = (day.weekday() + 1) % 7  # cron dow: Sunday=0
        dom_ok = day.day in doms
        dow_ok = py_wd in dows
        # cron rule: if both dom and dow are restricted, either may match
        dom_restricted = not doms.wildcard
        dow_restricted = not dows.wildcard
        # cron: when both are restricted they are OR-ed, not AND-ed
        day_ok = (dom_ok or dow_ok) if (dom_restricted and dow_restricted) \
            else (dom_ok if dom_restricted else dow_ok if dow_restricted else True)
        if day_ok and day.month in months:
            for h in hours:
                for mi in minutes:
                    cand = _resolve_local(
                        datetime.datetime(day.year, day.month, day.day, h, mi),
                        zone)
                    if cand is not None and cand > after:
                        return cand
        day = day + datetime.timedelta(days=1)
    return None


def next_run(schedule, after):
    """Next run datetime strictly after `after` (aware), or None."""
    if not schedule or not isinstance(schedule, dict):
        return None
    if not isinstance(after, datetime.datetime):
        return None
    if after.tzinfo is None:
        after = after.replace(tzinfo=datetime.timezone.utc)
    zone = schedule_zone(schedule)
    if zone is None:
        return None
    if schedule.get("cron"):
        return _cron_next(str(schedule["cron"]), after, zone)
    every = schedule.get("every")
    at = schedule.get("at") or "00:00"
    try:
        hh, mm = (int(x) for x in str(at).split(":")[:2])
    except Exception:
        hh, mm = 0, 0
    if every == "day":
        return _next_wall(after, zone, hh, mm)
    if every == "week":
        wd = schedule.get("weekday", 0)
        if isinstance(wd, str):
            names = ["monday", "tuesday", "wednesday", "thursday",
                     "friday", "saturday", "sunday"]
            wd = names.index(wd.lower()) if wd.lower() in names else 0
        try:
            wd = int(wd)
        except (TypeError, ValueError):
            return None
        return _next_wall(after, zone, hh, mm, wd)
    if every == "interval_hours":
        try:
            hours = float(schedule.get("hours") or 24)
        except (TypeError, ValueError):
            return None
        if hours <= 0:
            return None
        return after + datetime.timedelta(hours=hours)
    return None


def validate_schedule(schedule):
    """Problems with a schedule object; an empty list means it is usable."""
    if schedule is None:
        return []
    if not isinstance(schedule, dict):
        return ["schedule must be an object"]
    problems = []
    if not schedule:
        # An empty object was accepted and then never due: a task that looks
        # scheduled and silently never runs.
        return ["schedule needs cron or every"]
    if schedule.get("cron") is not None:
        if _cron_fields(schedule["cron"]) is None:
            problems.append("cron %r is malformed" % (schedule["cron"],))
    every = schedule.get("every")
    if every is not None and every not in ("day", "week", "interval_hours"):
        problems.append("unknown schedule %r" % (every,))
    if every is None and schedule.get("cron") is None:
        problems.append("schedule needs cron or every")
    if every == "week" and schedule.get("weekday") is not None:
        weekday = schedule.get("weekday")
        names = ("monday", "tuesday", "wednesday", "thursday", "friday",
                 "saturday", "sunday")
        if isinstance(weekday, str):
            ok = weekday.lower() in names
        elif isinstance(weekday, bool):
            ok = False
        else:
            try:
                ok = 0 <= int(weekday) <= 6
            except (TypeError, ValueError):
                ok = False
        if not ok:
            problems.append("weekday must be 0-6 or a day name")
    if every == "interval_hours":
        try:
            if float(schedule.get("hours") or 24) <= 0:
                problems.append("hours must be positive")
        except (TypeError, ValueError):
            problems.append("hours must be a number")
    at = schedule.get("at")
    if at is not None:
        try:
            hh, mm = (int(x) for x in str(at).split(":")[:2])
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                problems.append("at %r is not a time" % (at,))
        except (TypeError, ValueError):
            problems.append("at %r is not a time" % (at,))
    zone_name = schedule.get("timezone") or schedule.get("tz")
    if zone_name is not None and not _valid_zone(zone_name):
        problems.append("unknown timezone %r" % (zone_name,))
    return problems


def is_due(pipeline, last_run_iso, now=None):
    """True when the pipeline's schedule is due at `now`."""
    if not isinstance(pipeline, dict):
        return False
    sched = pipeline.get("schedule")
    if not sched or not isinstance(sched, dict):
        return False
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    if last_run_iso:
        try:
            last = datetime.datetime.fromisoformat(last_run_iso)
        except (TypeError, ValueError):
            return False
        if last.tzinfo is None:
            last = last.replace(tzinfo=datetime.timezone.utc)
    else:
        return True
    try:
        nr = next_run(sched, last)
    except Exception:
        return False
    return nr is not None and nr <= now


def suggest_pipelines(entries, min_count=3):
    """Frequent consecutive (tool, action) sequences in the journal."""
    seq = [(e.get("tool"), e.get("action")) for e in entries if e.get("tool")]
    found = []
    for n in (3, 2):
        counts = {}
        for i in range(len(seq) - n + 1):
            key = tuple(seq[i:i + n])
            counts[key] = counts.get(key, 0) + 1
        for key, count in sorted(counts.items(), key=lambda kv: -kv[1]):
            if count >= min_count:
                found.append({
                    "name": "suggested_%d" % (len(found) + 1),
                    "steps": [{"tool": t, "action": a} for t, a in key],
                    "count": count})
    return found[:10]


# --- creating a pipeline ---------------------------------------------------
#
# The recorder is the easy path only when the same turns already happened.
# These helpers are the deliberate path: describe what should happen (in
# natural language, from a template, or as steps), preview it without side
# effects, and save it in one call. Nothing here knows a particular tool: the
# registry supplies names, actions, fields and phrasing.

PIPELINE_TEMPLATES = {
    "chain": {
        "description": "Explicit steps, chained in the order given.",
        "params": {
            "steps": {"description": "step objects (tool, action, args)",
                      "required": True},
            "schedule": {"description": "optional schedule object",
                         "default": None},
        },
        "steps": "{steps}",
        "schedule": "{schedule}",
    },
    "create_then_verify": {
        "description": "Create one record, then read it back by a field.",
        "params": {
            "tool": {"description": "record tool name", "required": True},
            "values": {"description": "fields to create", "required": True},
            "verify_by": {"description": "field to read back",
                          "default": "id"},
        },
        "steps": [
            {"id": "s1", "tool": "{tool}", "action": "create",
             "args": "{values}"},
            {"id": "s2", "tool": "{tool}", "action": "query",
             "args": {"{verify_by}": "${s1.record.{verify_by}}"},
             "depends_on": ["s1"],
             "condition": {"step": "s1", "result_ok": True}},
        ],
    },
    "daily_query": {
        "description": "Ask one tool every day and keep the answer.",
        "params": {
            "tool": {"description": "record tool name", "required": True},
            "filters": {"description": "query fields",
                        "default": {}},
            "at": {"description": "local time HH:MM", "default": "09:00"},
        },
        "steps": [
            {"id": "s1", "tool": "{tool}", "action": "query",
             "args": "{filters}"},
        ],
        "schedule": {"every": "day", "at": "{at}"},
    },
}


def templates():
    """The reusable recipes, for a client that has to show them."""
    return [{"name": name,
             "description": t.get("description") or "",
             "params": t.get("params") or {}}
            for name, t in sorted(PIPELINE_TEMPLATES.items())]


def _render_template_value(value, params, where="value"):
    if isinstance(value, str):
        exact = re.fullmatch(r"\{([A-Za-z_]\w*)\}", value)
        if exact:
            key = exact.group(1)
            if key in params:
                return params[key]
            raise ValueError("%s needs parameter %r" % (where, key))

        def repl(m):
            key = m.group(1)
            if key not in params:
                raise ValueError("%s needs parameter %r" % (where, key))
            got = params[key]
            return got if isinstance(got, str) else json.dumps(got)

        return re.sub(r"\{([A-Za-z_]\w*)\}", repl, value)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = _render_template_value(k, params, where) \
                if isinstance(k, str) else k
            out[key] = _render_template_value(v, params, where)
        return out
    if isinstance(value, list):
        return [_render_template_value(v, params, where) for v in value]
    return value


def from_template(name, params=None, pipeline_name_=None):
    """Build a pipeline from one of the reusable templates.

    Missing parameters fall back to their declared default; a template that
    still needs one raises ValueError naming it, rather than producing a
    pipeline with a literal "{tool}" step.
    """
    tpl = PIPELINE_TEMPLATES.get(str(name))
    if tpl is None:
        raise ValueError("unknown template %r (have: %s)"
                         % (name, ", ".join(sorted(PIPELINE_TEMPLATES))))
    given = dict(params or {})
    for key, spec in (tpl.get("params") or {}).items():
        if key not in given and "default" in spec:
            given[key] = spec["default"]
    rendered = _render_template_value(tpl.get("steps"), given,
                                      "template %r" % name)
    if isinstance(rendered, dict):
        rendered = [rendered]
    if not isinstance(rendered, list):
        raise ValueError("template %r did not produce a step list" % name)
    out = {"name": pipeline_name(pipeline_name_ or name),
           "version": 1, "steps": rendered, "schedule": None}
    if tpl.get("schedule") is not None:
        out["schedule"] = _render_template_value(
            tpl["schedule"], given, "template %r" % name)
    return normalize_pipeline(out)


_ACTION_WORDS = (
    ("delete", ("delete", "remove", "drop", "discard", "forget")),
    ("edit", ("edit", "update", "change", "rename", "modify", "set")),
    ("query", ("query", "find", "search", "list", "show", "look up",
               "lookup", "get", "read", "check", "fetch")),
    ("create", ("create", "add", "record", "save", "log", "store",
                "capture", "note", "insert", "track", "buy", "purchase",
                "order")),
)
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:;|->|→|\n|\bthen\b|\bafter that\b|\band then\b|\bnext\b"
    r"|\bfollowed by\b)\s*", re.I)
_QUOTED = re.compile(r"[\"'`]([^\"'`]+)[\"'`]")
_KV = re.compile(r"\b([A-Za-z_][\w -]*?)\s*(?:=|:)\s*"
                 r"(\"[^\"]*\"|'[^']*'|[^\s,;]+)")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_MONEY = re.compile(r"(?:[$€£]\s*)?-?\d[\d,]*(?:\.\d+)?")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_STOP = frozenset((
    "a", "an", "the", "to", "for", "with", "of", "and", "or", "my", "me",
    "please", "it", "that", "this", "same", "again", "new", "into", "on",
    "in", "from", "by", "using", "use", "all", "any", "some"))


def _tool_entries(tools):
    if isinstance(tools, dict):
        out = []
        for name, spec in tools.items():
            if isinstance(spec, dict):
                entry = dict(spec)
                entry.setdefault("name", name)
                out.append(entry)
        return out
    return [t for t in (tools or []) if isinstance(t, dict) and t.get("name")]


def _match_action(clause):
    low = clause.lower()
    for action, words in _ACTION_WORDS:
        for word in words:
            if re.search(r"\b%s\b" % re.escape(word), low):
                return action, word
    return None, None


def _tool_score(clause, tool):
    low = clause.lower()
    words = set(re.findall(r"[a-z0-9_]+", low))
    score = 0
    name = str(tool.get("name") or "").lower()
    if name and (name in words or re.search(r"\b%s\b" % re.escape(name), low)):
        score += 6
    for kw in tool.get("keywords") or []:
        if str(kw).lower() in words:
            score += 3
    for group in (tool.get("nouns") or {}).values():
        if isinstance(group, list):
            score += sum(1 for n in group if str(n).lower() in words)
    for field in (tool.get("fields") or {}):
        if str(field).lower() in words:
            score += 1
    return score


def _match_tool(clause, tools):
    scored = sorted(((_tool_score(clause, t), str(t.get("name")), t)
                     for t in tools), key=lambda x: (-x[0], x[1]))
    if not scored or scored[0][0] <= 0:
        return None, []
    best = scored[0][0]
    tied = [t for score, _n, t in scored if score == best]
    return tied[0], tied


_FIELD_ALIASES = {
    "title": ("title", "name", "subject", "item", "what", "about", "thing",
              "label", "summary"),
    "contact": ("contact", "person", "who", "email", "for"),
    "amount": ("amount", "value", "price", "cost", "total", "money", "sum"),
    "date": ("date", "when", "due", "deadline", "day"),
    "id": ("id", "record", "record_id", "target"),
}


def _norm_key(key):
    return re.sub(r"\s+", "_", str(key or "").strip().lower()).rstrip("s")


def _field_for_key(key, fields):
    want = _norm_key(key)
    for field in fields or {}:
        if _norm_key(field) == want:
            return field
    for field, aliases in _FIELD_ALIASES.items():
        if field in (fields or {}) and want in aliases:
            return field
    return None


def _field_category(fields, field):
    return str((fields or {}).get(field) or "").lower()


def _typed_value(value, category):
    text = str(value).strip()
    cat = str(category or "").lower()
    if any(w in cat for w in ("money", "amount", "price", "number", "count")):
        m = _MONEY.search(text.replace(",", ""))
        if m:
            try:
                num = float(m.group(0).replace("$", "").replace("€", "")
                            .replace("£", ""))
                return int(num) if num.is_integer() else num
            except ValueError:
                pass
    if "bool" in cat:
        return text.lower() in ("1", "true", "yes", "on")
    return text


def _unquote(text):
    text = str(text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        return text[1:-1]
    return text


def _best_field_for_value(value, fields, used):
    free = [f for f in (fields or {}) if f not in used and f != "id"]
    if not free:
        return None
    text = str(value)
    cats = {f: _field_category(fields, f) for f in free}

    def prefer(markers):
        for field in free:
            if any(m in cats[field] for m in markers):
                return field
        return None

    if "@" in text:
        hit = prefer(("person", "contact", "email"))
        if hit:
            return hit
    if _DATE.fullmatch(text):
        hit = prefer(("date", "day"))
        if hit:
            return hit
    m = _MONEY.fullmatch(text)
    if m and any(ch.isdigit() for ch in text):
        hit = prefer(("money", "amount", "price", "number"))
        if hit:
            return hit
    for field in free:
        if any(w in cats[field] for w in ("keyword", "title", "subject",
                                         "name", "text")):
            return field
    return free[0]


def _phrase_regex(pattern):
    parts = re.split(r"\{([A-Za-z_]\w*)\}", str(pattern))
    out = ""
    for i, part in enumerate(parts):
        if i % 2 == 0:
            out += re.escape(part)
        elif not "".join(parts[i + 1:]):
            # a trailing slot has nothing to stop at, so a lazy match would
            # capture one character ("buy milk" -> title "m")
            out += r"(?P<%s>.+)" % part
        else:
            out += r"(?P<%s>.+?)" % part
    return out


def _match_phrasing(clause, tool):
    """Args from the tool's declared phrasing, if one matches the clause."""
    fields = tool.get("fields") or {}
    for entry in tool.get("phrasing") or []:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
        pattern, slots = entry
        try:
            m = re.search(_phrase_regex(pattern), clause, re.I)
        except re.error:
            continue
        if not m:
            continue
        args = {}
        for key, value in (m.groupdict() or {}).items():
            field = _field_for_key(key, fields) or key
            args[field] = _typed_value(value, _field_category(fields, field))
        for field, sub in (slots or {}).items():
            if field in args or not isinstance(sub, str):
                continue
            try:
                sm = re.search(_phrase_regex(sub), clause, re.I)
            except re.error:
                continue
            if sm:
                got = next((v for v in (sm.groupdict() or {}).values() if v),
                           None)
                if got is not None:
                    args[field] = _typed_value(
                        got, _field_category(fields, field))
        return args
    return None


def _extract_args(clause, tool, action):
    fields = tool.get("fields") or {}
    phrased = _match_phrasing(clause, tool)
    if phrased is not None:
        return phrased
    args = {}
    seen = set()
    for m in _KV.finditer(clause):
        field = _field_for_key(m.group(1), fields)
        value = _unquote(m.group(2))
        if field and field not in args:
            args[field] = _typed_value(value, _field_category(fields, field))
            seen.add(value)
    for m in _QUOTED.finditer(clause):
        value = m.group(1)
        if value in seen:
            continue
        field = _best_field_for_value(value, fields, args)
        if field:
            args[field] = _typed_value(value, _field_category(fields, field))
            seen.add(value)
    for m in _EMAIL.finditer(clause):
        value = m.group(0)
        if value in seen:
            continue
        field = _best_field_for_value(value, fields, args)
        if field:
            args[field] = value
            seen.add(value)
    for m in _DATE.finditer(clause):
        value = m.group(0)
        if value in seen:
            continue
        field = next((f for f in fields
                      if "date" in _field_category(fields, f)), None)
        if field:
            args[field] = value
            seen.add(value)
    money_field = next((f for f in fields
                        if any(w in _field_category(fields, f)
                               for w in ("money", "amount", "price"))), None)
    number_field = next((f for f in fields
                         if any(w in _field_category(fields, f)
                                for w in ("number", "count", "qty"))), None)
    # A date or a clock time is full of digits; reading 2026 as an amount is
    # worse than leaving the amount empty.
    numeric_text = _DATE.sub(" ", clause)
    numeric_text = re.sub(r"\b\d{1,2}:\d{2}\b", " ", numeric_text)
    if money_field and money_field not in args:
        m = re.search(r"[$€£]?\s*\d[\d,]*(?:\.\d+)?", numeric_text)
        if m and any(ch.isdigit() for ch in m.group(0)):
            args[money_field] = _typed_value(
                m.group(0), _field_category(fields, money_field))
    elif number_field and number_field not in args:
        m = re.search(r"\b\d[\d,]*(?:\.\d+)?\b", numeric_text)
        if m:
            args[number_field] = _typed_value(
                m.group(0), _field_category(fields, number_field))
    person_field = next((f for f in fields
                         if any(w in _field_category(fields, f)
                                for w in ("person", "contact"))), None)
    title_field = _field_for_key("title", fields) \
        or next((f for f in fields if f != "id"), None)
    for m in re.finditer(
            r"\b(with|for|from|by|about)\s+"
            r"([A-Za-z][\w'-]*(?:\s+[A-Za-z][\w'-]*){0,2})", clause):
        prep, value = m.group(1).lower(), m.group(2).strip()
        words = [w for w in value.split()
                 if w.lower() not in _STOP
                 and w.lower() != str(tool.get("name") or "").lower()
                 and w.lower() not in {str(k).lower()
                                       for k in tool.get("keywords") or []}]
        value = " ".join(words[:2]).strip(" .")
        if not value:
            continue
        if prep == "with" and person_field and person_field not in args:
            args[person_field] = value
        elif title_field and title_field not in args:
            args[title_field] = _typed_value(
                value, _field_category(fields, title_field))
    titled = re.search(r"\b(?:called|named|titled)\s+([^,;]+)", clause, re.I)
    if titled and not any(f in args for f in ("title", "name", "subject")):
        field = _field_for_key("title", fields)
        if field:
            args[field] = _typed_value(titled.group(1).strip(),
                                      _field_category(fields, field))
    if action == "create" and not args:
        m = re.search(
            r"\b(?:create|add|record|save|log|store|capture|note|insert|"
            r"track|buy|purchase|order)\s+(?:(?:a|an|the)\s+)?(.+?)"
            r"(?:\s+(?:to|into|in|for|with)\s+.*)?$", clause, re.I)
        if m:
            value = m.group(1).strip(" .")
            title = _field_for_key("title", fields) \
                or next(iter(fields or {}), None)
            if value and title:
                args[title] = _typed_value(
                    value, _field_category(fields, title))
    if action == "query":
        return args
    return args


def _slug_request(text, fallback="pipeline"):
    words = [w for w in re.findall(r"[A-Za-z0-9]+", str(text or "").lower())
             if w not in _STOP]
    return pipeline_name("-".join(words[:6]) or fallback)


def _time_of_day(text):
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", text or "", re.I)
    if not m:
        return "09:00"
    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = (m.group(3) or "").lower()
    if ampm == "pm" and hour < 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    hour = max(0, min(23, hour))
    minute = max(0, min(59, minute))
    return "%02d:%02d" % (hour, minute)


def parse_schedule(text):
    """A schedule object from a phrase ("every day at 9", "weekdays", cron).

    Returns None when the phrase names no recurrence: guessing a schedule from
    "sometimes" would create a task that silently never runs.
    """
    low = str(text or "").strip().lower()
    if not low:
        return None
    if len(low.split()) == 5:
        return {"cron": low}
    at = _time_of_day(low)
    m = re.search(r"every\s+(\d+)\s*hours?", low)
    if m:
        return {"every": "interval_hours", "hours": int(m.group(1))}
    if "hour" in low:
        return {"every": "interval_hours", "hours": 1}
    days = ("monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday")
    if "weekday" in low:
        hh, mm = (int(x) for x in at.split(":"))
        return {"cron": "%d %d * * 1-5" % (mm, hh)}
    named = next((d for d in days if d in low), None)
    if named and ("week" in low or "every" in low):
        return {"every": "week", "weekday": named, "at": at}
    if "week" in low:
        return {"every": "week", "weekday": 0, "at": at}
    if "day" in low or "daily" in low:
        return {"every": "day", "at": at}
    return None


_SCHEDULE_PHRASE = re.compile(
    r"\b(?:every\s+(?:\d+\s+hours?|day|week|weekday|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?"
    r"|daily(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?"
    r"|weekly(?:\s+on\s+\w+)?"
    r"|hourly)\b", re.I)


def _extract_schedule(text):
    m = _SCHEDULE_PHRASE.search(text or "")
    if not m:
        return None, text, None
    sched = parse_schedule(m.group(0))
    if sched is None:
        return None, text, "could not read the schedule %r" % m.group(0)
    if "cron" not in sched and "at" not in sched:
        # "daily shopping check at 08:00": the time can follow the words that
        # name the task, not the recurrence word itself
        tm = re.search(r"\bat\s+(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)", text,
                       re.I)
        if tm:
            sched["at"] = _time_of_day(tm.group(1))
    return sched, (text[:m.start()] + text[m.end():]), None


def _compose_step(clause, tools, index, fallback_tool=None, prev_step=None):
    """(step, needs, warnings) for one clause of a request."""
    clause = clause.strip(" .")
    if not clause:
        return None, [], []
    action, action_word = _match_action(clause)
    tool, tied = _match_tool(clause, tools)
    if tool is None and fallback_tool is not None:
        # a request usually names its tool once: "buy eggs then list shopping"
        tool = fallback_tool
        tied = []
    if tool is None and prev_step is not None:
        tool = next((t for t in tools
                     if t.get("name") == prev_step.get("tool")), None)
        tied = []
    needs = []
    warnings = []
    if tool is None:
        if action is None:
            return None, [], []
        needs.append("Which tool should handle %r?" % clause)
        return None, needs, warnings
    if len(tied) > 1:
        needs.append("Which tool did you mean for %r: %s?"
                     % (clause, ", ".join(t.get("name") for t in tied)))
    actions = [str(a) for a in (tool.get("actions") or [])]
    if action is None:
        action = "create" if "create" in actions else (
            "query" if "query" in actions else (actions[0] if actions else None))
    if action not in actions and actions:
        warnings.append("%s does not declare action %r (has: %s)"
                        % (tool.get("name"), action, ", ".join(actions)))
    args = _extract_args(clause, tool, action)
    step = {"id": "s%d" % index, "tool": tool.get("name"),
            "action": action, "args": args, "depends_on": []}
    if index > 1:
        prev = "s%d" % (index - 1)
        step["depends_on"] = [prev]
        if action in ("edit", "delete") and not (
                args.get("id") or args.get("record_id")):
            # the target is what the previous step produced; a field path
            # keeps it a live value instead of a frozen copy
            step["args"]["id"] = "${%s.record.id}" % prev
        if re.search(r"\b(it|that|same|again)\b", clause, re.I) and not args:
            step["args"] = {"id": "${%s.record.id}" % prev} \
                if action in ("edit", "delete") else {}
    elif action in ("edit", "delete") and not (
            args.get("id") or args.get("record_id")):
        needs.append("Which record should be %s?"
                     % ("deleted" if action == "delete" else "edited"))
    refs = _template_refs(step["args"])
    for ref in refs:
        sid = ref.split(".", 1)[0]
        if sid not in (step["depends_on"] or []):
            step["depends_on"].append(sid)
    if action == "create":
        for field in tool.get("required") or []:
            if field not in step["args"]:
                needs.append("What is the %s for %s?"
                             % (field, tool.get("name")))
    return step, needs, warnings


def compose_pipeline(request, tools, name=None, schedule=None):
    """Build a pipeline from a plain-language request and the tool registry.

    General by construction: the registry's own names, keywords, fields and
    phrasing decide what a clause means. A clause that names no tool (or ties
    between two) comes back as a question in `needs` instead of a guessed
    step, and the request is still parsed so a person can see the rest.
    """
    text = str(request or "").strip()
    entries = _tool_entries(tools)
    parsed_schedule, text, sched_warning = _extract_schedule(text)
    if schedule is None:
        schedule = parsed_schedule
    warnings = [sched_warning] if sched_warning else []
    clauses = [c for c in _CLAUSE_SPLIT.split(text) if c and c.strip()]
    steps, needs = [], []
    mentioned = [t for t in entries if _tool_score(text, t) > 0]
    fallback = mentioned[0] if len(mentioned) == 1 else None
    for clause in clauses:
        step, want, warn = _compose_step(
            clause, entries, len(steps) + 1, fallback_tool=fallback,
            prev_step=steps[-1] if steps else None)
        warnings.extend(warn)
        needs.extend(want)
        if step is not None:
            steps.append(step)
    pipeline = {"name": pipeline_name(name or _slug_request(text)),
                "version": 1, "steps": steps,
                "schedule": schedule}
    ok = bool(steps) and not needs
    if not clauses:
        needs.append("What should the pipeline do?")
    elif not steps and not needs:
        needs.append("I could not find a tool or action in %r" % text)
    return {"ok": ok, "pipeline": pipeline, "needs": needs,
            "warnings": warnings}


def suggest_fixes(violations):
    """Turn each validation violation into one actionable suggestion."""
    out = []
    for raw in violations or []:
        v = str(raw)
        fix = None
        m = re.search(r"unknown dependency (\S+)", v)
        if m:
            dep = m.group(1)
            fix = ("Add a step with id %r, or remove it from depends_on."
                   % dep)
        elif "template references unknown step" in v:
            fix = "Point the template at an existing step id, or add that step."
        elif "without a declared dependency" in v:
            m = re.search(r"references (\S+) without", v)
            fix = ("Add %s to this step's depends_on so the value is ready."
                   % (m.group(1) if m else "the step"))
        elif "dependency cycle" in v:
            fix = "Remove one depends_on edge that closes the loop."
        elif "duplicate step ids" in v:
            fix = "Give each step a distinct id."
        elif re.search(r"missing required arg (\S+)", v):
            m = re.search(r"missing required arg (\S+)", v)
            fix = ("Provide args.%s, for example as a literal or ${step}."
                   % m.group(1))
        elif re.search(r"expected (integer|number|boolean|array|object|string)", v):
            m = re.search(r"(\S+)\.(\S+): expected (\w+)", v)
            if m:
                fix = ("Pass %s.%s as a %s (a template result may still be "
                       "text unless the schema coerces it)."
                       % (m.group(1), m.group(2), m.group(3)))
        elif "not in enum" in v:
            fix = "Use one of the values the tool's schema allows."
        elif "not permitted" in v:
            fix = ("Ask an administrator to allow that tool, or use a tool "
                   "this caller may run.")
        elif "retries must be" in v:
            fix = "Use a whole number of retries from 0 to 3."
        elif "malformed condition" in v:
            fix = ("Use {\"step\": \"s1\", \"result_ok\": true} or "
                   "{\"step\": \"s1\", \"contains\": \"text\"}.")
        elif "condition step" in v and "not a dependency" in v:
            fix = "Add the condition's step to depends_on."
        elif "missing tool" in v or "has no tool" in v:
            fix = "Give the step a tool name."
        elif "pipeline has no steps" in v:
            fix = "Add at least one step."
        elif "cron" in v and "malformed" in v:
            fix = "Use five cron fields, e.g. \"0 9 * * 1-5\"."
        elif "weekday" in v:
            fix = "Use 0-6 or a day name (monday..sunday)."
        elif "timezone" in v:
            fix = "Use an IANA zone such as Europe/Madrid or UTC."
        elif "on_failure" in v:
            fix = "Use one step object or a non-empty list, each with a tool."
        out.append({"violation": v, "fix": fix or
                    "Fix this before saving; preview will not run a broken step."})
    return out


def _registry_specs(tools):
    """Validation specs derived from registry tool definitions."""
    type_of = {"keyword": "string", "person": "string", "date": "string",
               "money": "number", "number": "number", "count": "integer",
               "bool": "boolean", "boolean": "boolean"}
    specs = {}
    for name, spec in (tools or {}).items():
        if not isinstance(spec, dict):
            continue
        fields = spec.get("fields") or {}
        props = {}
        for field, category in fields.items():
            props[field] = {"type": type_of.get(str(category).lower(), "string")}
        props.setdefault("id", {"type": "string"})
        specs[name] = {"parameters": {
            "type": "object", "properties": props,
            "required": list(spec.get("required") or [])}}
    return specs


def preview_pipeline(pipeline, specs=None, permitted=None, ctl=None):
    """Everything known about a pipeline without running it.

    Validation, suggested fixes, execution order and per-step risk in one
    object: a person can approve a pipeline from this, and a dry run in the
    CLI/API/MCP returns exactly it.
    """
    violations = []
    if not isinstance(pipeline, dict):
        violations.append("pipeline must be an object")
        pipeline = {}
    verdict = validate_pipeline(pipeline, specs=specs, permitted=permitted)
    violations.extend(verdict["violations"])
    schedule = pipeline.get("schedule")
    if schedule is not None:
        violations.extend(validate_schedule(schedule))
    steps, _bad = _step_list(pipeline)
    order = _topo_order(steps) or []
    rows = []
    for step in order:
        sid = step.get("id")
        row = {"id": sid, "tool": step.get("tool"),
               "action": step.get("action"),
               "depends_on": list(step.get("depends_on") or []),
               "args": step.get("args") or {},
               "templates": sorted(set(_template_refs(
                   step.get("args") or {}))),
               "condition": step.get("condition"),
               "retries": step.get("retries", 0),
               "on_failure": bool(step.get("on_failure")),
               "confirm": bool(step.get("confirm"))}
        if ctl is not None:
            row["mutation"] = sg.is_mutation(ctl, step)
            tool = step.get("tool")
            tspec = (getattr(ctl, "tools", None) or {}).get(tool) \
                if isinstance(getattr(ctl, "tools", None), dict) else None
            row["record_step"] = bool(
                isinstance(tspec, dict)
                and step.get("action") in (tspec.get("actions") or []))
            row["requires_harness"] = not row["record_step"] \
                and not sg._host_routed(ctl, step.get("tool"))
        rows.append(row)
    destructive = [r["id"] for r in rows
                   if str(r.get("action")) in ("delete", "edit")]
    summary = {"steps": len(steps),
               "mutations": sum(1 for r in rows if r.get("mutation")),
               "destructive": destructive,
               "needs_approval": bool(destructive
                                      or any(r.get("confirm") for r in rows)),
               "scheduled": bool(schedule),
               "retrying": [r["id"] for r in rows if r.get("retries")],
               "compensating": [r["id"] for r in rows if r.get("on_failure")]}
    out = {"ok": not violations, "violations": violations,
           "fixes": suggest_fixes(violations), "steps": rows,
           "order": [r["id"] for r in rows], "summary": summary}
    if schedule:
        try:
            nxt = next_run(normalize_schedule(schedule),
                          datetime.datetime.now(datetime.timezone.utc))
            out["next_run"] = nxt.isoformat(timespec="seconds") if nxt else None
        except Exception as exc:
            out["next_run"] = None
            out["schedule_error"] = str(exc)
    return out


def normalize_pipeline(pipeline, chain=True):
    """Fill the safe defaults a hand-written pipeline usually omits."""
    if not isinstance(pipeline, dict):
        return pipeline
    out = dict(pipeline)
    out["name"] = pipeline_name(out.get("name") or "pipeline")
    try:
        out["version"] = max(1, int(out.get("version") or 1))
    except (TypeError, ValueError):
        out["version"] = 1
    out.setdefault("schedule", None)
    raw = out.get("steps")
    if isinstance(raw, list):
        steps = []
        for i, step in enumerate(raw):
            if not isinstance(step, dict):
                steps.append(step)
                continue
            s = dict(step)
            s.setdefault("id", "s%d" % (i + 1))
            s.setdefault("args", {})
            if chain and "depends_on" not in s and i > 0:
                s["depends_on"] = ["s%d" % i]
            steps.append(s)
        out["steps"] = steps
    return out


def create_pipeline(ctl, request=None, steps=None, template=None,
                    params=None, name=None, schedule=None, save=True,
                    dry_run=False, specs=None, permitted=None, tools=None):
    """Create a pipeline end to end, from one of three descriptions.

    Exactly one source is used, in this order: explicit `steps`, a
    `template` plus `params`, or a natural-language `request`. The result is
    normalised, validated and previewed; nothing is saved when it is invalid
    or `dry_run`, so a caller always gets the reason and a suggested fix.
    """
    try:
        if steps is not None:
            if not isinstance(steps, list):
                raise ValueError("steps must be a list")
            pipeline = {"name": name or "pipeline", "version": 1,
                        "steps": steps, "schedule": schedule}
        elif template is not None:
            pipeline = from_template(template, params, name)
            if schedule is not None:
                pipeline["schedule"] = schedule
        elif request is not None:
            tool_source = tools if tools is not None else getattr(
                ctl, "tools", {}) if ctl is not None else {}
            composed = compose_pipeline(request, tool_source, name=name,
                                        schedule=schedule)
            pipeline = composed["pipeline"]
            if not composed["ok"]:
                return {"ok": False, "error": "the request is not specific "
                        "enough yet", "pipeline": pipeline,
                        "needs": composed["needs"],
                        "warnings": composed["warnings"],
                        "violations": [], "fixes": []}
        else:
            raise ValueError("give steps, a template, or a request")
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "pipeline": None,
                "violations": [str(exc)], "fixes": []}
    pipeline = normalize_pipeline(pipeline)
    if name:
        pipeline["name"] = pipeline_name(name)
    if ctl is not None:
        if specs is None:
            specs = _registry_specs(getattr(ctl, "tools", {}) or {})
        try:
            host_specs = getattr(
                __import__("mcp_client")._host_for(ctl), "specs", None)
            if isinstance(host_specs, dict):
                specs = dict(specs or {})
                for tool, spec in host_specs.items():
                    specs.setdefault(tool, spec)
        except Exception:
            pass
    preview = preview_pipeline(pipeline, specs=specs,
                               permitted=permitted, ctl=ctl)
    if not preview["ok"]:
        return {"ok": False, "error": "pipeline is not valid",
                "pipeline": pipeline, "violations": preview["violations"],
                "fixes": preview["fixes"], "preview": preview}
    if dry_run or not save or ctl is None:
        return {"ok": True, "dry_run": True, "pipeline": pipeline,
                "preview": preview}
    path = save_pipeline(ctl, pipeline)
    return {"ok": True, "pipeline": pipeline, "path": path,
            "preview": preview}
