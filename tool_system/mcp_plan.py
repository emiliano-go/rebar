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

Guards: stop-on-failure, repeated-call detection, a turn budget, and at
most eight steps. Under the default checked policy (see resolve_policy) a
step is done only when its result meets the step's own done criterion, and
a failed step gets a bounded retry on a different call with the same
argument contract before the plan stops with a question. Structured
results are preserved whole (see mcp_client._result_text) instead of being
truncated into the next step's context.
"""
from core_py.loud import fell_back as _fell_back
import fnmatch
import json
import os
import re

try:
    PS = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'plan_state')
except ImportError:  # flat deployment: the organ package is not on the path
    PS = None

PLAN_SPLIT_RE = re.compile(
    r"\s*(?:\.\s+|,\s*then\s+|\bthen\b|\bafter that\b)\s*", re.I)
PARALLEL_SPLIT_RE = re.compile(r"\s*(?:\.\s+|\band\b)\s*", re.I)
SEQUENTIAL_RE = re.compile(r"\b(?:then|after that)\b", re.I)
MAX_STEPS = 8
MAX_PARALLEL = 4
MAX_TURNS = 25
RESULT_CAP = 8000

PARALLEL_ENV = "REBAR_MCP_PARALLEL"
PARALLEL_WRITES_ENV = "REBAR_MCP_PARALLEL_WRITES"

#: Which plan policy a turn runs.
#:
#: ``baseline`` counts a step done when the tool did not report an error.
#: ``checked`` first holds the result against the step's own done criterion
#: (see ``_expectation``) and, when it fails, spends a bounded retry on a
#: *different* call before stopping with a question instead of a wrong answer.
POLICIES = ("baseline", "checked")


def resolve_policy(explicit=None):
    """The policy for this call: explicit argument, then the environment.

    The environment switch exists so one process can A/B both policies on
    the same task without editing code; the default is the policy the
    measured suite kept.
    """
    if explicit in POLICIES:
        return explicit
    got = os.environ.get("REBAR_REASON_POLICY", "").strip().lower()
    return got if got in POLICIES else "checked"


def decompose(text):
    """Split a compound request into sequenced clauses (max MAX_STEPS)."""
    parts = [p.strip().strip(".!?") for p in PLAN_SPLIT_RE.split(text or "")]
    clauses = [p for p in parts if p]
    if len(clauses) > MAX_STEPS:
        clauses = clauses[:MAX_STEPS - 1] + [
            ". ".join(clauses[MAX_STEPS - 1:])]
    return clauses


def parallel_enabled():
    """Whether independent read-only calls may be batched.

    On unless the deployment opts out: ``REBAR_MCP_PARALLEL=0`` disables
    batching. Writes stay sequential regardless; they need the separate
    ``REBAR_MCP_PARALLEL_WRITES`` opt-in.
    """
    raw = (os.environ.get("REBAR_MCP_PARALLEL", "1") or "1").strip().lower()
    return raw in ("1", "true", "yes", "on")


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
    plan = getattr(ctl, "_mcp_plan", None)
    if isinstance(plan, dict) and plan.get("state") is not None:
        try:
            plan["state"].end_task()
        except Exception:
            _fell_back()
            pass
    try:
        del ctl._mcp_plan
    except AttributeError:
        pass
    # ToolCtl (the MCP proxy) keeps instance attributes in _local through
    # its __setattr__, its __delattr__ removes the local override; clearing the backing map is
    # the same removal for that shape.
    local = getattr(ctl, "_local", None)
    if isinstance(local, dict):
        local.pop("_mcp_plan", None)


#: Result texts that mean "the tool answered nothing", not "the tool
#: answered". Case-folded and stripped before the comparison.
_EMPTY_RESULTS = frozenset((
    "", "none", "null", "nil", "[]", "{}", "()", "empty",
    # mcp_client._result_text's wording for a result with no body
    "the tool came back empty.",
))

#: Result texts that are an explicit negative answer: the tool ran and
#: found nothing. Case-folded and stripped before the comparison. For a
#: search or query step that is an answer ("there are none"); for a step
#: that reads one named thing it means the read failed.
_NEGATIVE_RESULTS = frozenset((
    "no results", "no result", "not found", "no matches", "no match",
    "no data",
))

#: Steps whose job is to look something up, where "nothing matched" is a
#: legitimate outcome rather than a failed read.
_SEARCH_STEP_RE = re.compile(
    r"\b(?:search|find|look\s*up|lookup|query|list|scan|grep|count|tally)\b",
    re.I)

#: A step whose words ask for a count or a measure needs a number in its
#: result; anything else only needs a non-empty answer.
_ASK_NUMBER_RE = re.compile(
    r"\b(how many|how much|count|total|number of|sum|average|mean|roi|"
    r"rate|ratio|percent(?:age)?|price|cost|balance|score|revenue|"
    r"profit|margin)\b", re.I)


def _expectation(text):
    """The done criterion read from a step's own words.

    Deliberately weak: it can refute an empty or numberless result, never
    certify that a result is correct. A checked step is a step that was not
    refuted, and the report says "checked", never "verified".
    """
    return {"needs_number": bool(_ASK_NUMBER_RE.search(text or ""))}


def _check_result(step, text):
    """(ok, why) for one step result against its done criterion."""
    body = (text or "").strip()
    if body.lower() in _EMPTY_RESULTS:
        return False, "the result was empty"
    if (body.lower() in _NEGATIVE_RESULTS
            and not _SEARCH_STEP_RE.search(step.get("text") or "")):
        return False, "the step reads one thing and the tool found nothing"
    needs = (step.get("expect") or {}).get("needs_number")
    if needs and not re.search(r"\d", body):
        return False, "the step asked for a number and the result has none"
    return True, ""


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
                _fell_back()
                pass
        return s.lower().startswith("error")
    return False


def _params(f):
    return set((((f or {}).get("parameters") or {}).get("properties") or {}))


def _same_contract(f, bound):
    """Does a tool take exactly the argument names a failed call bound?

    A repair may swap the implementation but not the contract the step
    already bound: notes_search/files_search both take ``query`` and are
    readings of the same request, while a failed read (``path``) must not
    turn into a calendar write (``summary``).
    """
    return bool(bound) and _params(f) == set(bound)


def _propose(ctl, clause, offered, prev_texts, exclude=None, floor=0.25,
             like=None):
    """Discover+bind one clause. Returns (call, trace_note) or (None, reason).

    ``exclude`` is a set of call signatures already tried for this step.
    ``like`` is the set of argument names the failed call bound: on a retry
    the next candidate must take the same contract and score within
    ``floor`` of the best one, so a repair stays a re-reading of the same
    request instead of drifting to an unrelated tool.
    """
    import mcp_client as mc
    ranked, _delta = mc.discover(clause, offered)
    if not ranked:
        return None, "no offered tool matched step: %s" % clause
    top = ranked[0]
    best = [r for r in ranked if r[0] == top[0] and r[1] == top[1]]
    tried = set(exclude or ())
    if len(best) > 1 and not tried:
        return None, "step %r is ambiguous (%s); abstained" % (
            clause, ", ".join(r[2] for r in best))
    # The score floor keeps a repair near the original reading, but it is
    # measured against the best score only when nothing narrower is known.
    # With a bound contract (``like``) the contract itself is the guard, and
    # a perfectly good sibling tool can score far below a top match that
    # matched the clause's own tool name.
    limit = top[0] * floor if (tried and like is None) else None
    reasons = []
    seen = set()
    for r in ranked:
        if limit is not None and r[0] < limit:
            break
        f = r[3]
        if f.get("name") in seen:
            continue
        seen.add(f.get("name"))
        if like is not None and not _same_contract(f, like):
            reasons.append("%s takes a different contract" % f["name"])
            continue
        msgs = [{"role": "tool", "content": t} for t in prev_texts]
        args, missing, sources, _refused = mc._bind_call(ctl, clause, f, msgs)
        if missing:
            reasons.append("%s could not bind %s" % (f["name"],
                                                    ", ".join(missing)))
            continue
        call = mc._make_call(f, args, clause)
        if _signature(call) in tried:
            continue
        note = ""
        if any(s == "previous_result" for s in sources.values()):
            note = " (an argument came from a previous tool result)"
        return (call, note), None
    return None, (reasons[0] if reasons
                  else "every candidate call for the step was already tried")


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


# -- hierarchical plan state (advisory: the flat plan stays authoritative) --

def _plan_state_on():
    return (PS is not None
            and os.environ.get("REBAR_MCP_PLAN_STATE", "1").strip() != "0")


def _capabilities(offered):
    """The offered MCP tools as a capability hierarchy.

    The group is the first underscore-separated segment of the tool name
    (the namespace most catalogues already encode); it is only used to
    order the working set, never to hide a tool.
    """
    caps = []
    for tool in offered or []:
        fn = (tool or {}).get("function") or tool or {}
        name = fn.get("name")
        if not name:
            continue
        group = name.split("_")[0] if "_" in name else name
        caps.append(PS.Capability(
            name, group=group, provides=["result"], ops=[name],
            description=fn.get("description") or ""))
    return PS.CapabilityIndex(caps)


def _plan_state_start(steps, offered):
    """One PlanState for a decomposed request: a sequential chain of steps."""
    ps = PS.PlanState(owner=None, capabilities=_capabilities(offered),
                      root_goal=(steps[0]["text"] if steps else "plan"),
                      max_depth=3, max_breadth=max(4, len(steps)),
                      budget={"limit": MAX_TURNS, "unit": "turns"},
                      checks={"result": lambda v, n: v is not None})
    ids, prev = [], None
    for step in steps:
        fn = (step.get("call") or {}).get("function") or {}
        nid = ps.add_node(step["text"], parent=ps.root,
                          depends_on=[prev] if prev else [],
                          postconditions=["result"],
                          owner=fn.get("name") or None, check="result")
        ids.append(nid)
        prev = nid
    return ps, ids


def _plan_state_observe(plan, index, ok, text="", why=""):
    """Record one step outcome in the plan state; returns the node status.

    A step that checked out is a verified postcondition (and may write a
    fact); one that did not is a verified failure, so it gets a typed
    reflection with the repairs the retry path can actually take.  This is
    advisory: the existing retry/stop logic still decides.
    """
    ps = plan.get("state")
    ids = plan.get("state_nodes") or []
    if ps is None or index >= len(ids):
        return None
    nid = ids[index]
    ps.activate(nid)
    if ok:
        ps.observe(nid, "found", value=text, complete=True)
        ps.credit(nid, "done")
    else:
        ps.observe(nid, "missing", value=text, complete=False, reason=why)
        ps.reflect(nid, why or "step did not check out",
                   ["re-bind with the same contract",
                    "offer a wider tool set"])
        ps.credit(nid)
    return ps.node(nid).status


def start_plan(ctl, clauses, offered):
    """Propose step 1 of a decomposed request; None falls through."""
    if len(clauses) < 2:
        return None
    proposed, reason = _propose(ctl, clauses[0], offered, [])
    if proposed is None:
        return None
    call, note = proposed
    steps = [{"text": clauses[0], "call": call, "status": "proposed",
              "attempts": 1, "expect": _expectation(clauses[0])}]
    for clause in clauses[1:]:
        steps.append({"text": clause, "call": None, "status": "pending",
                      "attempts": 0, "expect": _expectation(clause)})
    ctl._mcp_plan = {"steps": steps, "results": [], "turns": 0,
                     "origin": clauses[0]}
    if _plan_state_on():
        ps, ids = _plan_state_start(steps, offered)
        ctl._mcp_plan["state"], ctl._mcp_plan["state_nodes"] = ps, ids
        ps.activate(ids[0])
    return {"content": "", "tool_calls": [call],
            "trace": "Plan of %d steps: step 1/ %d proposed%s."
                     % (len(steps), len(steps), note)}


def _final_report(plan, pol="baseline"):
    checked = sum(1 for s in plan["steps"] if s.get("checked"))
    head = "Plan complete (%d steps)" % len(plan["steps"])
    if pol == "checked":
        head += ", %d checked" % checked
    lines = [head + ":"]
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


def _offered(tools, allow, harmless, permit):
    """The tools a plan step may use, with the active profile applied.

    The permit is the same one the first step was filtered by. Re-deriving
    the list from the raw catalogue without it let a later plan step propose a
    tool the profile had refused for the first one.
    """
    import mcp_client as mc
    if permit is not None:
        return [t for t in (tools or [])
                if mc._fn(t) is not None and permit(mc._fn(t))]
    return mc.allowed(tools, allow, harmless)


def plan_advance(ctl, back, tools, messages, allow=None, harmless=None,
                 policy=None, permit=None):
    """Advance the active plan with one result or a whole batch of results."""
    import mcp_client as mc
    pol = resolve_policy(policy)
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
    failed_why = "the tool reported an error"
    for step in proposed:
        call_id = (step.get("call") or {}).get("id")
        if call_id not in assigned:
            continue
        result = assigned[call_id]
        step_index = plan["steps"].index(step)
        if _result_failed(result):
            _plan_state_observe(plan, step_index, False,
                                why="the tool reported an error")
            if failed is None:
                failed, failed_back = step, result
            continue
        text = mc._result_text(result)
        if pol == "checked":
            ok, why = _check_result(step, text)
            if not ok:
                _plan_state_observe(plan, step_index, False, text=text,
                                    why=why)
                if failed is None:
                    failed, failed_back, failed_why = step, result, why
                continue
            step["checked"] = True
        step["status"] = "done"
        step["result"] = text
        _plan_state_observe(plan, step_index, True, text=text)
    plan["results"] = [step.get("result") for step in plan["steps"]
                       if step.get("status") == "done"
                       and step.get("result") is not None]
    if failed is not None:
        fn = (failed.get("call") or {}).get("function") or {}
        cap = 3 if pol == "checked" else 2
        if len(proposed) == 1 and failed["attempts"] < cap:
            # Re-bind, don't replay: the failed result joins the binder's
            # previous-result context so the retry can adjust, and an
            # identical re-bind means the failure is deterministic --
            # stop instead of spending a retry on the same call. A checked
            # retry also excludes the calls already tried, so the second
            # attempt is a different reading and not a replay.
            failed["attempts"] += 1
            offered = _offered(tools, allow, harmless, permit)
            prev = plan["results"] + [mc._result_text(failed_back)]
            tried = failed.setdefault("tried", [])
            tried.append(_signature(failed["call"]))
            try:
                bound = set(json.loads(
                    ((failed["call"] or {}).get("function") or {}
                     ).get("arguments") or "{}"))
            except (TypeError, ValueError):
                bound = set()
            retried, _reason = _propose(ctl, failed["text"], offered, prev,
                                        exclude=tried if pol == "checked"
                                        else None,
                                        like=bound if pol == "checked"
                                        else None)
            if retried is not None:
                call, note = retried
                if _signature(call) not in tried:
                    failed["call"] = call
                    return {"content": "",
                            "tool_calls": [call],
                            "trace": "Step %s did not check out (%s); "
                                     "re-bound to %s and retrying%s."
                                     % (fn.get("name"), failed_why,
                                        call["function"]["name"], note)}
            _clear(ctl)
            done = [r for r in plan["results"]]
            tail = ("\nCompleted so far:\n" + "\n".join(done)) if done else ""
            question = ""
            if pol == "checked":
                question = ("\nWhich tool or value did you mean for %r? "
                            "I stopped rather than answer from an unchecked "
                            "result." % failed["text"])
            return {"content": "Plan stopped at step %s: its result "
                               "reported an error and a re-bind reproduced "
                               "the same call.%s%s"
                               % (fn.get("name"), tail, question),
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
        report = _final_report(plan, pol)
        _clear(ctl)
        return {"content": report, "tool_calls": None,
                "trace": "Plan finished; no step reported an error."}
    offered = _offered(tools, allow, harmless, permit)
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
    nxt["expect"] = _expectation(nxt["text"])
    idx = plan["steps"].index(nxt) + 1
    return {"content": "", "tool_calls": [call],
            "trace": "Step %d/%d proposed%s."
                     % (idx, len(plan["steps"]), note)}
