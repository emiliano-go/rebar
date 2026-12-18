#!/usr/bin/env python3
"""Multi-step orchestration over harness MCP tools (roadmap Phase 3).

A compound request decomposes into sequenced clauses (same split
discipline as the record-tool plan model: sentence boundaries,
"then", "after that" - never bare "and", never ';'). Each step is
discovered and bound through the ordinary catalogue/binder path;
later steps bind from earlier tool results with Phase 2 provenance
(previous_result). Plan state lives on the controller for the
conversation; the harness executes one call at a time and results
come back as tool messages, which advance/verify/fail the plan.

Guards: stop-on-failure with one retry, repeated-call detection,
a turn budget, and at most eight steps. Structured results are
preserved whole (see mcp_client._result_text) instead of being
truncated into the next step's context.
"""
import fnmatch
import json
import os
import re

PLAN_SPLIT_RE = re.compile(
    r"\s*(?:\.\s+|,\s*then\s+|\bthen\b|\bafter that\b)\s*", re.I)
PARALLEL_SPLIT_RE = re.compile(r"\s*(?:\.\s+|\band\b)\s*", re.I)
SEQUENTIAL_RE = re.compile(r"\b(?:then|after that)\b", re.I)
MAX_STEPS = 8
MAX_PARALLEL = 4
MAX_TURNS = 25
RESULT_CAP = 8000


def decompose(text):
    """Split a compound request into sequenced clauses (max MAX_STEPS)."""
    parts = [p.strip().strip(".!?") for p in PLAN_SPLIT_RE.split(text or "")]
    clauses = [p for p in parts if p]
    if len(clauses) > MAX_STEPS:
        clauses = clauses[:MAX_STEPS - 1] + [
            ". ".join(clauses[MAX_STEPS - 1:])]
    return clauses


def parallel_enabled():
    return os.environ.get("REBAR_MCP_PARALLEL", "").strip().lower() in (
        "1", "true", "yes", "on")


def parallel_writes_enabled():
    return os.environ.get("REBAR_MCP_PARALLEL_WRITES", "").strip().lower() in (
        "1", "true", "yes", "on")


def decompose_parallel(text):
    """Split independent clauses for one parallel batch, or return [].

    Sequencing words keep the ordered planner in charge.  A bare "and" is
    only a candidate split: start_parallel rejects the batch unless every
    clause binds on its own, which keeps argument lists like "add milk and
    eggs" as one request instead of two guesses.
    """
    raw = text or ""
    if SEQUENTIAL_RE.search(raw):
        return []
    parts = [p.strip().strip(".!?") for p in PARALLEL_SPLIT_RE.split(raw)]
    clauses = [p for p in parts if p]
    if len(clauses) < 2 or len(clauses) > MAX_PARALLEL:
        return []
    return clauses


def _state(ctl):
    return getattr(ctl, "_mcp_plan", None)


def _clear(ctl):
    try:
        del ctl._mcp_plan
    except AttributeError:
        pass
    # The engine handle is a proxy: __setattr__ keeps monkeypatches in its
    # local map, so deleting the attribute alone leaves the plan readable
    # and the next turn advances a plan that was already finished.
    local = getattr(ctl, "_local", None)
    if isinstance(local, dict):
        local.pop("_mcp_plan", None)


def _signature(call):
    fn = (call or {}).get("function") or {}
    return (fn.get("name"), fn.get("arguments") or "")


def _result_failed(msg):
    if isinstance(msg, dict) and msg.get("isError"):
        return True
    c = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(c, dict):
        return bool(c.get("isError") or c.get("error"))
    if isinstance(c, str):
        s = c.strip()
        if s.startswith("{"):
            try:
                d = json.loads(s)
                if isinstance(d, dict) and (d.get("isError") or d.get("error")):
                    return True
            except Exception:
                pass
        return s.lower().startswith("error")
    return False


def _propose(ctl, clause, offered, prev_texts):
    """Discover+bind one clause. Returns (call, trace_note) or (None, reason)."""
    import mcp_client as mc
    ranked, _delta = mc.discover(clause, offered)
    if not ranked:
        return None, "no offered tool matched step: %s" % clause
    top = ranked[0]
    best = [r for r in ranked if r[0] == top[0] and r[1] == top[1]]
    if len(best) > 1:
        return None, "step %r is ambiguous (%s); abstained" % (
            clause, ", ".join(r[2] for r in best))
    f = top[3]
    msgs = [{"role": "tool", "content": t} for t in prev_texts]
    args, missing, sources, _refused = mc._bind_call(ctl, clause, f, msgs)
    if missing:
        return None, "%s could not bind %s for step %r" % (
            f["name"], ", ".join(missing), clause)
    call = mc._make_call(f, args, clause)
    note = ""
    if any(s == "previous_result" for s in sources.values()):
        note = " (an argument came from a previous tool result)"
    return (call, note), None


def _fn_named(offered, name):
    for tool in offered or []:
        fn = (tool or {}).get("function") or {}
        if fn.get("name") == name:
            return fn
    return None


def _safe_for_parallel(fn, harmless=None):
    if parallel_writes_enabled():
        return True
    import mcp_client as mc
    if mc.tool_risk(fn) == "read":
        return True
    name = (fn or {}).get("name") or ""
    return any(fnmatch.fnmatchcase(name, pattern)
               for pattern in (harmless or []))


def start_parallel(ctl, clauses, offered, harmless=None):
    """Propose every independent clause as one parallel batch.

    Returns None when any clause fails to bind, needs a previous result, is
    unsafe to run beside other calls, or the batch would repeat a call.  The
    caller then falls back to the ordinary one-call/sequential path.
    """
    if len(clauses) < 2 or len(clauses) > MAX_PARALLEL:
        return None
    calls = []
    steps = []
    seen = set()
    for clause in clauses:
        proposed, _reason = _propose(ctl, clause, offered, [])
        if proposed is None:
            return None
        call, note = proposed
        if note:
            return None
        fn = _fn_named(offered, ((call or {}).get("function") or {}).get("name"))
        if fn is None or not _safe_for_parallel(fn, harmless):
            return None
        signature = _signature(call)
        if signature in seen:
            return None
        seen.add(signature)
        calls.append(call)
        steps.append({"text": clause, "call": call, "status": "proposed",
                      "attempts": 1, "batch": 0})
    ctl._mcp_plan = {
        "steps": steps,
        "results": [],
        "turns": 0,
        "origin": clauses[0],
        "parallel": True,
        "batch": {"id": 0, "calls": [call["id"] for call in calls]},
    }
    names = ", ".join(call["function"]["name"] for call in calls)
    return {"content": "", "tool_calls": calls,
            "trace": "Parallel batch of %d calls proposed: %s."
                     % (len(calls), names)}


def gather_results(plan, messages):
    """Collect trailing tool messages for the plan's proposed calls, in order."""
    if not plan:
        return []
    ids = [((step.get("call") or {}).get("id"))
           for step in plan.get("steps") or []
           if step.get("status") == "proposed"]
    ids = [call_id for call_id in ids if call_id]
    if not ids:
        return []
    trailing = []
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("role") == "tool":
            trailing.append(message)
        else:
            break
    trailing.reverse()
    by_id = {}
    leftovers = []
    for message in trailing:
        call_id = message.get("tool_call_id")
        if call_id in ids and call_id not in by_id:
            by_id[call_id] = message
        else:
            leftovers.append(message)
    # Older harnesses do not stamp tool_call_id; fall back to message order
    # only for the calls that are still waiting for a result.
    for call_id in ids:
        if call_id not in by_id and leftovers:
            by_id[call_id] = leftovers.pop(0)
    return [by_id[call_id] for call_id in ids if call_id in by_id]


def start_plan(ctl, clauses, offered):
    """Propose step 1 of a decomposed request; None falls through."""
    if len(clauses) < 2:
        return None
    proposed, reason = _propose(ctl, clauses[0], offered, [])
    if proposed is None:
        return None
    call, note = proposed
    steps = [{"text": clauses[0], "call": call, "status": "proposed",
              "attempts": 1}]
    for clause in clauses[1:]:
        steps.append({"text": clause, "call": None, "status": "pending",
                      "attempts": 0})
    ctl._mcp_plan = {"steps": steps, "results": [], "turns": 0,
                     "origin": clauses[0]}
    return {"content": "", "tool_calls": [call],
            "trace": "Plan of %d steps: step 1/ %d proposed%s."
                     % (len(steps), len(steps), note)}


def _final_report(plan):
    lines = ["Plan complete (%d steps):" % len(plan["steps"])]
    for i, step in enumerate(plan["steps"], 1):
        fn = (step["call"] or {}).get("function") or {}
        result = step.get("result")
        if result is None:
            result = ""
        head = result if len(result) <= RESULT_CAP else (
            result[:RESULT_CAP].rstrip()
            + " ... (truncated %d chars)" % (len(result) - RESULT_CAP))
        lines.append("%d. %s -> %s" % (i, fn.get("name"), head))
    return "\n".join(lines)


def plan_advance(ctl, back, tools, messages, allow=None, harmless=None):
    """Advance the active plan with one result or a whole batch of results."""
    import mcp_client as mc
    plan = _state(ctl)
    backs = list(back) if isinstance(back, (list, tuple)) else [back]
    if plan is None:
        return {"content": "\n".join(mc._summarise(b) for b in backs),
                "tool_calls": None,
                "trace": "A tool result came back, so this turn reports it "
                         "instead of deciding again."}
    plan["turns"] += 1
    proposed = [s for s in plan["steps"] if s["status"] == "proposed"]
    if not proposed:
        _clear(ctl)
        return {"content": "\n".join(mc._summarise(b) for b in backs),
                "tool_calls": None,
                "trace": "No proposed step was waiting for that result."}
    if plan["turns"] > MAX_TURNS:
        _clear(ctl)
        first = (proposed[0].get("call") or {}).get("function") or {}
        return {"content": "Plan timed out after %d turns at step %s."
                           % (MAX_TURNS, first.get("name")),
                "tool_calls": None,
                "trace": "Plan turn budget exceeded; stopped rather than "
                         "looping."}
    # Correlate by tool_call_id when the harness supplies it; otherwise use
    # the proposed order.  Only results for still-proposed steps count.
    by_id = {((step.get("call") or {}).get("id")): step for step in proposed}
    assigned = {}
    leftovers = list(backs)
    for result in list(leftovers):
        call_id = result.get("tool_call_id") if isinstance(result, dict) else None
        if call_id in by_id and call_id not in assigned:
            assigned[call_id] = result
            leftovers.remove(result)
    for step in proposed:
        call_id = (step.get("call") or {}).get("id")
        if call_id not in assigned and leftovers:
            assigned[call_id] = leftovers.pop(0)
    if not assigned:
        return {"content": "", "tool_calls": None,
                "trace": "No tool result matched the proposed call ids."}
    failed = None
    failed_back = None
    for step in proposed:
        call_id = (step.get("call") or {}).get("id")
        if call_id not in assigned:
            continue
        result = assigned[call_id]
        if _result_failed(result):
            if failed is None:
                failed, failed_back = step, result
            continue
        step["status"] = "done"
        step["result"] = mc._result_text(result)
    plan["results"] = [step.get("result") for step in plan["steps"]
                       if step.get("status") == "done"
                       and step.get("result") is not None]
    if failed is not None:
        fn = (failed.get("call") or {}).get("function") or {}
        if len(proposed) == 1 and failed["attempts"] < 2:
            # Re-bind, don't replay: the failed result joins the binder's
            # previous-result context so the retry can adjust, and an
            # identical re-bind means the failure is deterministic --
            # stop instead of spending the one retry on the same call.
            failed["attempts"] += 1
            offered = mc.allowed(tools, allow, harmless)
            prev = plan["results"] + [mc._result_text(failed_back)]
            retried, _reason = _propose(ctl, failed["text"], offered, prev)
            if retried is not None:
                call, note = retried
                if _signature(call) != _signature(failed["call"]):
                    failed["call"] = call
                    return {"content": "",
                            "tool_calls": [call],
                            "trace": "Step %s failed; re-bound and retrying "
                                     "once%s." % (fn.get("name"), note)}
            _clear(ctl)
            done = [r for r in plan["results"]]
            tail = ("\nCompleted so far:\n" + "\n".join(done)) if done else ""
            return {"content": "Plan stopped at step %s: its result "
                               "reported an error and a re-bind reproduced "
                               "the same call.%s" % (fn.get("name"), tail),
                    "tool_calls": None,
                    "trace": "Step failed; identical re-bind, plan stopped."}
        if len(proposed) == 1:
            _clear(ctl)
            done = list(plan["results"])
            tail = ("\nCompleted so far:\n" + "\n".join(done)) if done else ""
            return {"content": "Plan stopped at step %s: its result reported "
                               "an error.%s" % (fn.get("name"), tail),
                    "tool_calls": None,
                    "trace": "Step failed twice; plan stopped."}
        _clear(ctl)
        done = list(plan["results"])
        tail = ("\nCompleted so far:\n" + "\n".join(done)) if done else ""
        return {"content": "Plan stopped at step %s: its result reported an "
                           "error.%s" % (fn.get("name"), tail),
                "tool_calls": None,
                "trace": "Parallel batch stopped on a failed call."}
    remaining = [s for s in plan["steps"] if s.get("status") == "proposed"]
    if remaining:
        got = [step.get("result") for step in plan["steps"]
               if step.get("status") == "done" and step.get("result") is not None]
        return {"content": "\n".join(got), "tool_calls": None,
                "trace": "Partial batch result: %d call(s) still waiting."
                         % len(remaining)}
    nxt = next((s for s in plan["steps"] if s["status"] == "pending"), None)
    if nxt is None:
        report = _final_report(plan)
        _clear(ctl)
        return {"content": report, "tool_calls": None,
                "trace": "Plan finished; no step reported an error."}
    offered = mc.allowed(tools, allow, harmless)
    proposed, reason = _propose(ctl, nxt["text"], offered, plan["results"])
    if proposed is None:
        _clear(ctl)
        return {"content": "Plan stopped before step %r: %s"
                           % (nxt["text"], reason),
                "tool_calls": None,
                "trace": "Next step could not be bound; plan stopped."}
    call, note = proposed
    seen = {_signature(s["call"]) for s in plan["steps"] if s["call"]}
    if _signature(call) in seen:
        _clear(ctl)
        return {"content": "Plan stopped: step %r would repeat an earlier "
                           "call exactly." % nxt["text"],
                "tool_calls": None,
                "trace": "Repeated-call detection stopped the plan."}
    nxt["call"] = call
    nxt["status"] = "proposed"
    nxt["attempts"] = 1
    idx = plan["steps"].index(nxt) + 1
    return {"content": "", "tool_calls": [call],
            "trace": "Step %d/%d proposed%s."
                     % (idx, len(plan["steps"]), note)}
