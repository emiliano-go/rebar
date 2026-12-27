"""Goal extraction, backward helper repair, and effect coverage for MT.

The legacy multi-turn planner is lexical and clause-local.  This module puts
a goal gate around its output without introducing a language model:

* the clause's requested action is the *protected goal* (its explicit
  intent method, or the terminal call of the clause plan);
* a pure helper is kept only when removing it makes a later call fail;
* a plan is rejected when replay errors, a protected goal disappears, or a
  mutating goal leaves no observable state change;
* missing prerequisites are added by asking the agent's own repair and
  precondition providers, then replay-verifying the complete candidate.

Everything is driven by the live catalogue, the clause text, and the replay
oracle; no benchmark answer or expected call is read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from organ.mt_plan_score import PlanWindow, PlanWindowScorer

_NAME_SPLIT = re.compile(r"([a-z])([A-Z])")
_WORD = re.compile(r"[A-Za-z0-9_]+")


def _materialize_refs(agent: Any, calls: Iterable[Any]) -> list[Any] | None:
    """Resolve Ref placeholders against a replay of their own prefix."""
    out = []
    results = []
    for call in calls:
        args = dict(getattr(call, "args", {}) or {})
        if any(type(value).__name__ == "Ref" for value in args.values()):
            try:
                for key, value in list(args.items()):
                    if type(value).__name__ == "Ref":
                        args[key] = value.resolve(results)
            except Exception:
                return None
            call = type(call)(call.name, args)
        out.append(call)
        try:
            got, _digest = agent.replay(out)
        except Exception:
            return None
        results = got
    return out


def _call_text(call: Any) -> str:
    render = getattr(call, "render", None)
    return render() if callable(render) else str(call)


def _method_name(call: Any) -> str:
    return str(getattr(call, "name", "") or "")


def _error(result: Any) -> bool:
    low = str(result).lower()
    return "error" in low or "cannot" in low or "not found" in low


def _read_only(agent: Any, call: Any) -> bool:
    method = agent.method(_method_name(call)) if hasattr(agent, "method") else None
    if method is None:
        return False
    name = _method_name(call)
    prefixes = ("get_", "list_", "search_", "view_", "display_", "check_",
                "estimate_", "compute_", "find", "grep", "cat", "ls", "pwd",
                "du", "wc", "tail", "diff", "sort", "mean", "max_value",
                "min_value", "sum_values", "absolute_value", "power",
                "round_number", "square_root", "percentage", "logarithm")
    return name.startswith(prefixes)


def _name_tokens(name: str) -> set[str]:
    spaced = _NAME_SPLIT.sub(r"\1 \2", str(name or "")).replace("_", " ")
    return {w.lower() for w in _WORD.findall(spaced)}


def _primary_token(name: str) -> str:
    parts = [w.lower() for w in _WORD.findall(
        _NAME_SPLIT.sub(r"\1 \2", str(name or "")).replace("_", " "))]
    return parts[0] if parts else ""


def _clause_words(clause: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(str(clause or ""))}


def _intent_method_name(agent: Any, clause: str) -> str:
    fn = getattr(agent, "_intent_method", None)
    if not callable(fn):
        return ""
    try:
        method = fn(clause)
    except Exception:
        return ""
    return str(getattr(method, "name", "") or "")


def _ref_producers(calls: list[Any]) -> set[int]:
    out: set[int] = set()
    for call in calls:
        for value in (getattr(call, "args", {}) or {}).values():
            if type(value).__name__ == "Ref":
                try:
                    out.add(int(value.index))
                except Exception:
                    pass
    return out


def _verb_family(clause: str) -> set[str]:
    """All operation verbs in the clause, not only its first six words."""
    try:
        try:
            import bfcl_mt_agent as A
        except Exception:
            import tool_system.bfcl_mt_agent as A
        out = set()
        for word in A.words(clause):
            out |= (A._VERB_FAMILY.get(word)
                    or A._VERB_FAMILY.get(A._stem(word)) or set())
        return out
    except Exception:
        return set()


def _arg_mentioned(clause: str, value: Any) -> bool:
    if not isinstance(value, str):
        return False
    raw = value.strip().lower()
    if not raw:
        return False
    low = str(clause or "").lower()
    if raw in low or raw.rstrip("s") in low:
        return True
    # "archive directory" names the live directory "Archived": a short stem
    # match is enough for navigation evidence.
    for word in _clause_words(clause):
        if len(raw) >= 4 and len(word) >= 4 and (
                raw[:5] in word or word[:5] in raw):
            return True
    return False


def protected_indices(agent: Any, clause: str, calls: list[Any]) -> list[int]:
    """Indices that represent the request, not optional helpers.

    The terminal call is always protected.  A call is also protected when its
    method is the clause's explicit intent, its method-name tokens occur in
    the clause, or a later call consumes its result through a Ref.  Multiple
    protected calls in one clause are therefore kept for compound requests.
    """
    calls = list(calls or ())
    if not calls:
        return []
    keep = {len(calls) - 1}
    keep |= _ref_producers(calls)
    intent = _intent_method_name(agent, clause)
    words = _clause_words(clause)
    # Use the whole turn for verb evidence: a later fragment ("make sure to
    # create the directory") supplies the verb for a helper planned while
    # processing the earlier clause.
    family = _verb_family(str(getattr(agent, "turn_text", "") or "")
                          + " " + str(clause or ""))
    for index, call in enumerate(calls):
        name = _method_name(call)
        tokens = _name_tokens(name)
        if ((intent and name == intent) or (tokens & words)
                or name in family or (tokens & family)):
            keep.add(index)
        # Authentication is a required side effect even when the mock API
        # would still accept the follow-up call without it.
        if name in ("authenticate_twitter", "message_login", "ticket_login"):
            keep.add(index)
        # A navigation call is a request when the clause names its folder.
        if name == "cd":
            args = getattr(call, "args", {}) or {}
            if any(_arg_mentioned(clause, value) for value in args.values()):
                keep.add(index)
    return sorted(i for i in keep if 0 <= i < len(calls))


def _replay_ok(agent: Any, calls: list[Any]):
    try:
        results, digest = agent.replay(calls)
    except Exception:
        return False, ["Error: replay"], None
    return not any(_error(r) for r in results), results, digest


def prune_helpers(agent: Any, clause: str, calls: list[Any]):
    """Drop calls whose removal still replays cleanly.

    A removed call must be a non-protected helper.  This keeps invariants
    that are genuinely needed by later calls (navigation, auth) and removes
    stale repeats or unnecessary helpers.  The terminal goal call is never
    removed, so read-only requests remain observably answered.
    """
    calls = list(calls or ())
    if len(calls) <= 1:
        return calls, []
    try:
        resolved = _materialize_refs(agent, calls)
        if resolved is not None:
            calls = resolved
    except Exception:
        pass
    protected = set(protected_indices(agent, clause, calls))
    dropped: list[Any] = []
    changed = True
    while changed:
        changed = False
        for index in range(len(calls) - 1, -1, -1):
            if index in protected:
                continue
            candidate = calls[:index] + calls[index + 1:]
            if not candidate:
                continue
            ok, _results, _digest = _replay_ok(agent, candidate)
            if not ok:
                continue
            dropped.append(calls[index])
            calls = candidate
            protected = {i if i < index else i - 1
                         for i in protected if i != index}
            changed = True
            break
    return calls, dropped


def addition_candidates(agent: Any, call: Any, result: Any) -> list[list[Any]]:
    """Replay-checked candidates that repair one failing call."""
    out: list[list[Any]] = []
    method = agent.method(_method_name(call)) if hasattr(agent, "method") else None
    try:
        pre = agent._preconditions(method) if method is not None else []
    except Exception:
        pre = []
    if pre:
        out.append(list(pre) + [call])
    try:
        fixes = agent._repair(call, result)
    except Exception:
        fixes = []
    if fixes:
        # A provider may return a replacement retry for the failed call
        # (same name) or pure helpers to put before it.
        if any(_method_name(fix) == _method_name(call) for fix in fixes):
            out.append(list(fixes))
        else:
            out.append(list(fixes) + [call])
    return out


def add_helpers(agent: Any, clause: str, calls: list[Any],
                max_rounds: int = 3):
    """Backward-chase failed preconditions until the plan replays clean."""
    calls = list(calls or ())
    for _round in range(max_rounds):
        ok, results, _digest = _replay_ok(agent, calls)
        if ok:
            return calls
        for index, (call, result) in enumerate(zip(calls, results or [])):
            if not _error(result):
                continue
            for replacement in addition_candidates(agent, call, result):
                candidate = calls[:index] + replacement + calls[index + 1:]
                # Do not insert identical adjacent calls forever.
                renders = [_call_text(x) for x in candidate]
                if len(renders) != len(set(renders)):
                    continue
                ok2, _r2, _d2 = _replay_ok(agent, candidate)
                if ok2:
                    return candidate
        break
    return calls


def effect_coverage(agent: Any, clause: str, calls: list[Any],
                    protected: Iterable[Any] | None = None):
    """(ok, details) for the effect gate.

    Hard requirements: the plan replays without error, every protected goal
    call is present, and at least one call remains.  A mutating goal must
    leave an observable state delta; a read-only goal must return a result.
    """
    calls = list(calls or ())
    if not calls:
        return False, {"reason": "empty_plan"}
    ok, results, after = _replay_ok(agent, calls)
    if not ok:
        return False, {"reason": "replay_error", "results": results}
    protected = list(protected or ())
    if protected:
        renders = {_call_text(c) for c in calls}
        missing = [c for c in protected if _call_text(c) not in renders]
        if missing:
            return False, {"reason": "missing_goal",
                           "missing": [_call_text(c) for c in missing]}
    before = agent.replay([])[1] if hasattr(agent, "replay") else None
    mutating = [c for c in calls if not _read_only(agent, c)]
    state_delta = before != after
    # A read-only request is satisfied by its returned result.  A mutating
    # request must change the public state; otherwise the call was a no-op.
    if mutating and not state_delta:
        return False, {"reason": "no_state_delta",
                       "mutating": [_call_text(c) for c in mutating]}
    return True, {"reason": "covered", "state_delta": state_delta}


@dataclass
class GoalPlan:
    calls: list[Any] = field(default_factory=list)
    dropped: list[Any] = field(default_factory=list)
    protected: list[Any] = field(default_factory=list)
    source: str = "legacy"
    reason: str = ""
    scored: list[dict] = field(default_factory=list)


def _main_request_clause(clause: str) -> str:
    """Drop a leading adverbial clause ("After the transfer, ...")."""
    return re.sub(
        r"^(?:after|before|once|when|while|upon|following)\b[^,;]*[,;]\s*",
        "", str(clause or "").strip(), flags=re.I).strip() or str(clause or "")


def synthesize_goals(agent: Any, clause: str, calls: list[Any]) -> list[Any]:
    """Plan an unrepresented action the clause's verbs explicitly name.

    The legacy matcher picks one method for the whole clause.  A compound
    request can therefore lose a second requested action ("open X and
    generate a directory Y").  We ask the catalogue's own experts for a
    method whose verb family is in the clause and whose arguments are
    grounded in the clause, then append it only when the combined plan
    replays cleanly.
    """
    clause = _main_request_clause(clause)
    family = _verb_family(clause)
    if not family:
        return []
    have = {_method_name(c) for c in calls}
    methods = getattr(agent, "catalogue", {}) or {}
    candidates = []
    for name, method in methods.items():
        if name in have:
            continue
        tokens = _name_tokens(name)
        if not ((name in family) or (_primary_token(name) in family)
                or (tokens & family and _primary_token(name) in tokens
                    and _primary_token(name) in family)):
            continue
        # Only synthesize a candidate that the scope head sees as a
        # requested action.  A condition/mode/quoted/already-done mention
        # must not grow into extra calls.
        try:
            from organ.clause_scope_head import is_requested as _scope_requested
            if not _scope_requested(clause, name):
                continue
        except Exception:
            pass
        cls = str(getattr(method, "class_name", "") or "")
        expert = "Filesystem" if "filesystem" in cls.lower() else cls
        planner = getattr(agent, "_plan_" + expert, None)
        if not callable(planner):
            continue
        try:
            plan = planner(method, clause)
        except Exception:
            continue
        if not isinstance(plan, list) or not plan:
            continue
        # The action needs grounded evidence in this clause, not just a
        # method-name coincidence.
        args = [value for call in plan for value in
                (getattr(call, "args", {}) or {}).values()]
        if not any(_arg_mentioned(clause, value) for value in args):
            continue
        present = {_call_text(c) for c in calls}
        new_calls = [c for c in plan if _call_text(c) not in present]
        if not new_calls:
            continue
        combined = list(calls) + new_calls
        # Move a helper the synthesized plan placed before its own call to
        # the front, but never duplicate a call already in the plan.
        ok, _results, _digest = _replay_ok(agent, combined)
        if not ok:
            combined = new_calls + list(calls)
            ok, _results, _digest = _replay_ok(agent, combined)
            if ok:
                candidates.append(new_calls + list(calls))
                continue
        if ok:
            candidates.append(new_calls)
    return candidates[0] if candidates else []


def _before_digest(agent: Any):
    try:
        return agent.replay([])[1]
    except Exception:
        return None


def plan_clause(agent: Any, clause: str, calls: list[Any],
                case_calls: list[Any] | None = None,
                window: PlanWindow | None = None,
                scorer: PlanWindowScorer | None = None) -> GoalPlan:
    """Build replay-clean, goal-covering candidates and pick the best."""
    original = list(calls or ())
    if not original:
        return GoalPlan([], [], [], "empty", "no_calls")
    protected_idx = protected_indices(agent, clause, original)
    protected = [original[i] for i in protected_idx]
    pruned, dropped = prune_helpers(agent, clause, original)
    repaired = add_helpers(agent, clause, pruned)
    try:
        from organ.mt_precondition_organ import filter_plan
        repaired = filter_plan(agent, clause, repaired)
    except Exception:
        pass
    extra_goals = synthesize_goals(agent, clause, repaired)
    synthesized = repaired + extra_goals if extra_goals else repaired
    variants = [
        ("legacy", original, False),
        ("goal_pruned", pruned, False),
        ("goal_repaired", repaired, False),
        ("goal_synth", synthesized, False),
    ]
    if case_calls:
        variants.append(("case_memory", list(case_calls), True))
    # Deduplicate by rendered call list.
    unique = []
    seen = set()
    for source, plan_calls, case_match in variants:
        key = tuple(_call_text(c) for c in plan_calls)
        if key in seen or not plan_calls:
            continue
        seen.add(key)
        unique.append((source, plan_calls, protected, case_match))
    scorer = scorer or PlanWindowScorer()
    before = _before_digest(agent)
    choice = scorer.choose(agent, clause, unique, window=window, before=before)
    if choice is None:
        # No variant passed the hard gate; return the original so the
        # caller's own repair path can still act.
        return GoalPlan(original, dropped, protected, "legacy",
                        "no_covered_candidate")
    source, chosen, _protected, scored = choice
    ok, detail = effect_coverage(agent, clause, chosen, protected)
    if not ok:
        # Reject the coverage failure when another valid candidate exists.
        remaining = [item for item in scored
                     if tuple(_call_text(c) for c in item["calls"])
                     != tuple(_call_text(c) for c in chosen)]
        for item in sorted(remaining, key=lambda x: x["score"], reverse=True):
            ok2, detail2 = effect_coverage(agent, clause, item["calls"],
                                           protected)
            if ok2:
                return GoalPlan(list(item["calls"]), dropped, protected,
                                item["source"], detail2.get("reason", "covered"),
                                scored)
        return GoalPlan(original, dropped, protected, "legacy",
                        detail.get("reason", "uncovered"), scored)
    return GoalPlan(list(chosen), dropped, protected, source,
                    detail.get("reason", "covered"), scored)
