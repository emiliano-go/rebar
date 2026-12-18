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
            params = spec.get("parameters") or {}
            args = s.get("args") or {}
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


def _substitute(value, results):
    if isinstance(value, str) and "${" in value:
        def repl(m):
            ref = m.group(1)
            if "." in ref:
                sid, field = ref.split(".", 1)
                raw = results.get(sid, "")
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and field in parsed:
                        return str(parsed[field])
                except Exception:
                    pass
                return raw
            return results.get(ref, m.group(0))
        return re.sub(r"\$\{([^}]+)\}", repl, value)
    if isinstance(value, dict):
        return {k: _substitute(v, results) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, results) for v in value]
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


def run_pipeline(ctl, pipeline, specs=None, results=None, gate=None,
                 key=None, resume=True):
    if gate is not None and key and resume \
            and hasattr(gate, "run_lock"):
        with gate.run_lock():
            return _run_pipeline_body(
                ctl, pipeline, specs=specs, results=results, gate=gate,
                key=key, resume=resume)
    return _run_pipeline_body(
        ctl, pipeline, specs=specs, results=results, gate=gate, key=key,
        resume=resume)


def _run_pipeline_body(ctl, pipeline, specs=None, results=None, gate=None,
                       key=None, resume=True):
    """Execute steps in dependency order.

    Host-routed steps execute in-process; harness steps pause with
    awaiting_harness + the pending call (feed its result back via
    `results` to resume). Returns {status, results, ...}.

    With a `gate` (run_ledger.RunGate) the run is exactly-once for `key`: the
    steps already recorded are skipped on a resume, a finished slot is
    reported as skipped, and each step is checkpointed after it ran.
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
        args = _substitute(step.get("args") or {}, results)
        if _has_unresolved_template(args):
            return {"status": "failed", "failed_step": sid,
                    "reason": "unresolved template in args for step %s" % sid,
                    "results": results, "skipped": skipped}
        tool = step.get("tool")
        if not isinstance(tool, str) or not tool:
            # a directly persisted file can lack the tool validation catches;
            # failing with a sentence beats a KeyError that looks like a crash
            return {"status": "failed", "failed_step": sid,
                    "reason": "step %s has no tool" % sid,
                    "results": results, "skipped": skipped}
        # A durable intent with no result means the mutation may have landed:
        # decide from the write path's evidence, never from elapsed time.
        outcome = sg.guard_step(ctl, gate, run_id, step, args, persisted,
                                intents, results, skipped)
        if outcome is sg.RECONCILED:
            continue
        if outcome is not None:
            return outcome
        spec = specs.get(tool)
        call = {"id": "pipe_%s" % sid, "type": "function",
                "function": {"name": tool,
                             "arguments": json.dumps(args, default=str)}}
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
                    comp_args = _substitute(comp_step.get("args") or {}, comp_results)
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


def save_pipeline(ctl, pipeline, name=None):
    name = name or pipeline.get("name") or "pipeline"
    path = os.path.join(pipelines_dir(ctl), "%s.yaml" % name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        import yaml
        with open(path, "w") as fh:
            yaml.dump(pipeline, fh, sort_keys=False)
    except ImportError:
        with open(path, "w") as fh:
            json.dump(pipeline, fh, indent=1)
    return path


def load_pipeline(ctl, name):
    path = os.path.join(pipelines_dir(ctl), "%s.yaml" % name)
    with open(path) as fh:
        text = fh.read()
    try:
        import yaml
        data = yaml.safe_load(text)
    except ImportError:
        data = json.loads(text)
    return data


def list_pipelines(ctl):
    d = pipelines_dir(ctl)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".yaml"))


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
