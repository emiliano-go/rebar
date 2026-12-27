"""Verifier-in-the-loop candidate decoding for multi-turn turns.

The learned ranker proposes tool candidates; the candidate's arguments are
bound from the typed dialogue state and the turn text; the schema plus the
mock executor must both accept the call before it can be emitted.  A rejected
candidate never mutates the real environment because ``filter_calls`` replays
on a deep copy.  No benchmark field is consulted: candidates come from the
offered catalogue and verification uses only the public schema and mock APIs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from organ.mt_dry_run import filter_calls
from organ.mt_plan import specs_from_catalogue

_STOP = set(
    "a an the to of for and or with given please could can you i need help "
    "do this that it is are be on in at from by me my we our yours".split())


@dataclass
class VerifiedCall:
    name: str
    args: dict
    why: str = "mt_verified_candidate"


def _informative(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9_]+", str(text or "").lower())
            if len(t) > 1 and t not in _STOP}


def _method_spec(method: Any) -> dict:
    name = str(getattr(method, "name", ""))
    return specs_from_catalogue({name: method}).get(name, {})


def _method_tokens(method: Any) -> set[str]:
    spec = _method_spec(method)
    parts = [str(getattr(method, "name", "")),
             str(spec.get("description", ""))]
    props = ((spec.get("parameters") or {}).get("properties") or {})
    for key, prop in props.items():
        parts.append(str(key))
        if isinstance(prop, dict):
            parts.append(str(prop.get("description", "")))
    return _informative(" ".join(parts))


def has_evidence(text: str, method: Any) -> bool:
    """Require at least one non-stopword overlap with the schema."""
    return bool(_informative(text) & _method_tokens(method))


def candidate_names(agent: Any, text: str, limit: int = 12) -> list[str]:
    """Rank the offered catalogue with the learned retriever, else lexical."""
    methods = list((getattr(agent, "catalogue", {}) or {}).values())
    if not methods:
        return []
    try:
        from organ.mt_retrieval_rank import rank_methods
        names = [str(getattr(m, "name", "")) for m in methods]
        scores = rank_methods(str(text or ""), methods)
        order = sorted(range(len(names)), key=lambda i: (-float(scores[i]), i))
        return [names[i] for i in order if names[i]][:max(1, int(limit))]
    except Exception:
        pass
    try:
        from organ.mt_retrieval import retrieve_specs
        specs = specs_from_catalogue(getattr(agent, "catalogue", {}) or {})
        return list(retrieve_specs(str(text or ""), specs,
                                   top_k=max(1, int(limit))).keys())
    except Exception:
        return []


def _missing(method: Any, args: dict) -> list[str]:
    return [str(p) for p in (getattr(method, "required", ()) or ())
            if args.get(p) in (None, "", [], {})]


def arg_variants(agent: Any, method: Any, text: str,
                 max_variants: int = 3) -> list[dict]:
    """Build a few schema-bound argument dictionaries, best effort first."""
    variants: list[dict] = []
    seen: set[str] = set()

    def add(value: Any) -> None:
        if not isinstance(value, dict):
            return
        key = repr(sorted((str(k), repr(v)) for k, v in value.items()))
        if key not in seen:
            seen.add(key)
            variants.append(dict(value))

    try:
        state_bound = agent._state_bind_args(method, {})
    except Exception:
        state_bound = {}
    add(state_bound)
    try:
        add(agent._bind_with_organ(method, str(text or ""), state_bound))
    except Exception:
        pass
    try:
        named = dict(state_bound)
        named.update(agent._named_values(method, str(text or "")))
        add(named)
    except Exception:
        pass
    return variants[:max(1, int(max_variants))]


def verified_calls(agent: Any, text: str, candidates: Iterable[str] | None = None,
                   limit: int = 12, max_variants: int = 3
                   ) -> tuple[list[VerifiedCall], dict]:
    """Return the first candidate that passes schema + mock replay.

    The returned report is safe to log: it contains only offered method names
    and verifier outcomes, never benchmark answers.
    """
    names = list(candidates) if candidates is not None else candidate_names(
        agent, text, limit=limit)
    report = {"candidates": names[:max(0, int(limit))], "tried": 0,
              "dropped_schema": 0, "dropped_exec": 0, "chosen": None}
    for name in report["candidates"]:
        method = agent.method(name)
        if method is None:
            continue
        if not has_evidence(text, method):
            report["dropped_schema"] += 1
            continue
        for args in arg_variants(agent, method, text,
                                 max_variants=max_variants):
            if _missing(method, args):
                report["dropped_schema"] += 1
                continue
            report["tried"] += 1
            call = VerifiedCall(name, args)
            try:
                kept, outcome = filter_calls(agent, [call])
            except Exception:
                kept, outcome = [], {"dropped_schema": 0, "dropped_exec": 1}
            report["dropped_schema"] += int(outcome.get("dropped_schema", 0))
            report["dropped_exec"] += int(outcome.get("dropped_exec", 0))
            if kept:
                report["chosen"] = name
                return kept[:1], report
    return [], report


def drop_unbound_required(agent: Any, calls: Iterable[Any]
                          ) -> tuple[list[Any], dict]:
    """Drop calls whose schema-required slots remain unbound after binding."""
    kept = []
    dropped = []
    for call in list(calls or []):
        method = agent.method(getattr(call, "name", ""))
        if method is None:
            kept.append(call)
            continue
        missing = _missing(method, dict(getattr(call, "args", {}) or {}))
        if missing:
            dropped.append({"name": getattr(call, "name", ""),
                            "missing": missing})
            continue
        kept.append(call)
    return kept, {"kept": len(kept), "dropped": dropped}
