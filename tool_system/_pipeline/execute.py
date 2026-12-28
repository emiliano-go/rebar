"""Template substitution, step execution and the pipeline run body."""
from core_py.loud import fell_back as _fell_back
import json

import os

import re

import sys

import threading

try:                     # POSIX only; the lock degrades to no lock there
    import fcntl
except ImportError:      # pragma: no cover - non-POSIX host
    fcntl = None

import contextlib

import run_ledger

import step_guard as sg
from .build import _EXACT_TEMPLATE, _coerce_param, _condition_shape_ok, _has_unresolved_template, _inner_parameters, _resolve_ref, _step_list, _topo_order, pipelines_dir, record_entry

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
        _fell_back()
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
            _fell_back()
            params = None
    return params if isinstance(params, dict) else {}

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
    # A persisted pipeline is user-editable, and the runner is what a tick
    # calls without validate first. Duplicate ids used to collapse to one
    # step in the topological order (the second silently never ran), and a
    # non-list depends_on raised TypeError out of the tick.
    ids = [s.get("id") for s in steps]
    if len(set(ids)) != len(ids):
        return {"status": "failed", "reason": "duplicate step ids",
                "results": results}
    for s in steps:
        deps = s.get("depends_on")
        if deps is not None and (not isinstance(deps, list)
                                 or any(not isinstance(d, str) for d in deps)):
            return {"status": "failed", "failed_step": s.get("id"),
                    "reason": "step %s has malformed depends_on"
                              % s.get("id"), "results": results}
        if s.get("args") is not None and not isinstance(s.get("args"), dict):
            return {"status": "failed", "failed_step": s.get("id"),
                    "reason": "step %s args must be an object" % s.get("id"),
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
                            _fell_back()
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
                    _fell_back()
                    pass
            fh.close()
