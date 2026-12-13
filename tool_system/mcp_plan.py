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
import hashlib
import json
import re

PLAN_SPLIT_RE = re.compile(
    r"\s*(?:\.\s+|,\s*then\s+|\bthen\b|\bafter that\b)\s*", re.I)
MAX_STEPS = 8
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


def _state(ctl):
    return getattr(ctl, "_mcp_plan", None)


def _clear(ctl):
    try:
        del ctl._mcp_plan
    except AttributeError:
        pass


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
    for i, (step, result) in enumerate(
            zip(plan["steps"], plan["results"]), 1):
        fn = (step["call"] or {}).get("function") or {}
        head = result if len(result) <= RESULT_CAP else (
            result[:RESULT_CAP].rstrip()
            + " ... (truncated %d chars)" % (len(result) - RESULT_CAP))
        lines.append("%d. %s -> %s" % (i, fn.get("name"), head))
    return "\n".join(lines)


def plan_advance(ctl, back, tools, messages, allow=None, harmless=None):
    """Advance the active plan with a tool result that just came back."""
    import mcp_client as mc
    plan = _state(ctl)
    if plan is None:
        return {"content": mc._summarise(back), "tool_calls": None,
                "trace": "A tool result came back, so this turn reports it "
                         "instead of deciding again."}
    plan["turns"] += 1
    step = next((s for s in plan["steps"] if s["status"] == "proposed"), None)
    if step is None:
        _clear(ctl)
        return {"content": mc._summarise(back), "tool_calls": None,
                "trace": "No proposed step was waiting for that result."}
    fn = (step["call"] or {}).get("function") or {}
    if plan["turns"] > MAX_TURNS:
        _clear(ctl)
        return {"content": "Plan timed out after %d turns at step %s."
                           % (MAX_TURNS, fn.get("name")),
                "tool_calls": None,
                "trace": "Plan turn budget exceeded; stopped rather than "
                         "looping."}
    if _result_failed(back):
        if step["attempts"] < 2:
            step["attempts"] += 1
            return {"content": "",
                    "tool_calls": [step["call"]],
                    "trace": "Step %s failed; retrying once."
                             % fn.get("name")}
        _clear(ctl)
        done = [r for r in plan["results"]]
        tail = ("\nCompleted so far:\n" + "\n".join(done)) if done else ""
        return {"content": "Plan stopped at step %s: its result reported "
                           "an error.%s" % (fn.get("name"), tail),
                "tool_calls": None,
                "trace": "Step failed twice; plan stopped."}
    step["status"] = "done"
    plan["results"].append(mc._result_text(back))
    nxt = next((s for s in plan["steps"] if s["status"] == "pending"), None)
    if nxt is None:
        report = _final_report(plan)
        _clear(ctl)
        return {"content": report, "tool_calls": None,
                "trace": "Plan finished; all steps verified."}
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
