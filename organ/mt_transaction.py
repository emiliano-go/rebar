"""Transactional candidate planning for multi-turn tool calls.

The symbolic planner and the learned head produce candidate call sequences.
This module puts each candidate through the agent's sandbox replay and scores
the result before anything touches the real environment:

* replay must complete without an error;
* every proposed call must bind its required arguments;
* argument values that are grounded in the current turn earn support;
* redundant calls (for example a trailing zero-argument duplicate of a method
  already called with arguments) are removed when a shorter plan replays
  cleanly.

It is deliberately model-free and catalogue-driven, so it can sit in front of
any environment without benchmark-specific rules.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class CandidateResult:
    calls: tuple
    source: str
    replay_ok: bool
    score: float
    results: tuple = ()
    digest: object = None
    reasons: tuple = ()


def _call_parts(call):
    if isinstance(call, dict) and "name" in call:
        return str(call.get("name") or ""), dict(call.get("args") or {})
    if isinstance(call, dict) and len(call) == 1:
        name, args = next(iter(call.items()))
        return str(name), dict(args or {})
    return str(getattr(call, "name", "") or ""), dict(
        getattr(call, "args", {}) or {})


def _call_required(agent, name):
    method = agent.method(name) if hasattr(agent, "method") else None
    return tuple(getattr(method, "required", ()) or ()) if method else ()


def _tokens(text):
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def _arg_support(call, turn_text):
    _name, args = _call_parts(call)
    words = _tokens(turn_text)
    support = 0.0
    for value in args.values():
        if isinstance(value, (str, int, float, bool)):
            raw = str(value).strip().lower()
            if not raw:
                continue
            vals = _TOKEN_RE.findall(raw)
            if raw in words:
                support += 1.0
            elif vals and vals[0] in words:
                support += 0.5
            elif len(raw) >= 4 and any(
                    raw in word or word in raw for word in words
                    if len(word) >= 4):
                support += 0.25
    return support


def _has_required(agent, call):
    name, args = _call_parts(call)
    required = _call_required(agent, name)
    return all(param in args and args[param] not in (None, "")
               for param in required)


def redundant_variants(calls):
    """Original plan plus safe shorter plans (zero-arg duplicate removal)."""
    plans = [tuple(calls)]
    names_with_args = {
        _call_parts(call)[0] for call in calls
        if any(v not in (None, "") for v in _call_parts(call)[1].values())
    }
    keep = []
    for call in calls:
        name, args = _call_parts(call)
        if name in names_with_args and not args:
            continue
        keep.append(call)
    if len(keep) != len(calls) and keep:
        plans.append(tuple(keep))
    return plans


def _error_of(result):
    text = str(result)
    low = text.lower()
    if "error" in low or "cannot" in low or "not found" in low:
        return text
    return None


def evaluate(agent, calls, turn_text, source="plan"):
    calls = list(calls)
    reasons = []
    if not calls:
        return CandidateResult((), source, False, float("-inf"),
                               reasons=("empty_plan",))
    for call in calls:
        if not _has_required(agent, call):
            reasons.append("missing_required")
    if reasons:
        return CandidateResult(tuple(calls), source, False, float("-inf"),
                               reasons=tuple(reasons))
    try:
        before, _ = agent.replay([])
        results, after = agent.replay(calls)
    except Exception as exc:
        return CandidateResult(tuple(calls), source, False, float("-inf"),
                               reasons=("replay_exception:%s" % type(exc).__name__,))
    if any(_error_of(result) is not None for result in results):
        return CandidateResult(tuple(calls), source, False, float("-inf"),
                               results=tuple(results), reasons=("replay_error",))
    support = sum(_arg_support(call, turn_text) for call in calls)
    # Keep useful calls; prefer grounded calls and real state transitions, and
    # use call count only as a tiny tie-break so an extra call is not free.
    state_change = 1.0 if after != before else 0.0
    score = support + 0.5 * state_change - 0.01 * len(calls)
    return CandidateResult(tuple(calls), source, True, score,
                           results=tuple(results), digest=after)


def choose_plan(agent, calls, turn_text, extra_plans=()):
    """Pick the highest-scoring replay-clean candidate; fall back to input."""
    plans = [(tuple(calls), "symbolic")]
    for plan in extra_plans:
        plans.append((tuple(plan), "extra"))
    seen = set()
    scored = []
    for plan, source in plans:
        for variant in redundant_variants(plan):
            key = tuple(str(getattr(c, "render", lambda: c)()) for c in variant)
            if key in seen:
                continue
            seen.add(key)
            scored.append(evaluate(agent, variant, turn_text, source=source))
    valid = [candidate for candidate in scored if candidate.replay_ok]
    if not valid:
        return tuple(calls), None
    best = max(valid, key=lambda c: (c.score, -len(c.calls)))
    if best.calls == tuple(calls):
        return tuple(calls), best
    return list(best.calls), best
