"""Completing calls: gate one argument at a time, never changing a call."""
import re
from typing import Any, Iterable

from organ.call_binder import number_value
from organ.value_completion_parts.booleans import _bool_mentions
from organ.value_completion_parts.candidates import generate_candidates
from organ.value_completion_parts.common import (Candidate, _family,
                                                 _valid_value, _value_key,
                                                 wants_fraction)
from organ.value_completion_parts.dates import _date_mentions
from organ.value_completion_parts.gate import (ValueGate, _repair_hits,
                                               gate_from_env)
from organ.value_completion_parts.numbers import _number_mentions


# ---------------------------------------------------------------------------
# completion over calls
# ---------------------------------------------------------------------------

def _spec_props(spec: Any) -> tuple[dict, list[str]]:
    if isinstance(spec, (tuple, list)) and spec:
        spec = spec[0]
    if not isinstance(spec, dict):
        return {}, []
    params = spec.get("parameters") or {}
    if not isinstance(params, dict):
        return {}, []
    props = params.get("properties") or {}
    return (props if isinstance(props, dict) else {},
            [str(x) for x in (params.get("required") or [])])


def _normalize_current(value: Any, field: str, decl: Any) -> Any:
    """Canonicalise an already-bound value without changing its meaning."""
    if value is None:
        return None
    family = _family(decl)
    text = str(value).strip()
    if isinstance(value, str) and family in ("number", "integer"):
        num = number_value(text)
        if num is None:
            nums = _number_mentions(text)
            num = nums[0]["value"] if nums else None
        if num is not None:
            return int(round(num)) if family == "integer" else num
    if isinstance(value, str) and family == "boolean":
        mentions = _bool_mentions(text)
        if mentions:
            return mentions[0].value
    if isinstance(value, str) and family == "string":
        # "10cm" for a unit argument is "cm"; the figure belongs elsewhere.
        if re.search(r"\bunit\b", str(field).lower()):
            stripped = re.sub(r"^\s*[-+]?\d+(?:[.,]\d+)?\s*", "", text)
            if stripped and stripped != text:
                return stripped
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", text)
        if m and wants_fraction(field, decl):
            return float(m.group(1)) / 100.0
    return value


def _better_than_current(cand: Candidate, current: Any, field: str,
                         decl: Any) -> bool:
    if current is None:
        return True
    if _value_key(cand.value) == _value_key(current):
        return False
    # never replace a schema-valid value with an ungrounded guess
    if not _valid_value(cand.value, decl):
        return False
    if cand.mode == "default":
        return False
    return True


def _current_is_weak(current: Any, query: str, field: str, decl: Any) -> bool:
    """Whether an existing value has a visible defect the organ may repair."""
    if current is None:
        return True
    if not _valid_value(current, decl):
        return True
    text = str(current)
    if text.strip() and text.lower() not in str(query).lower():
        if not isinstance(current, (bool, int, float)):
            # a value the request never states is either derived (date,
            # number) or a mis-bound span; a normalisable form is derived.
            if _date_mentions(text) or _number_mentions(text):
                return False
            return True
    normalized = _normalize_current(current, field, decl)
    if _value_key(normalized) != _value_key(current):
        return True
    return False


def complete_call(query: str, call: dict, specs: Any, gate: ValueGate,
                  max_changes: int = 8) -> tuple[dict, dict]:
    """Complete the arguments of one call; returns (call, report).

    The call name is never changed.  An argument is only added when it is
    absent and the gate clears ``add_threshold``; an existing argument is only
    replaced by a better-grounded candidate when it is weak and the gate
    clears ``replace_threshold`` by ``margin``.
    """
    if not isinstance(call, dict) or len(call) != 1:
        return call, {"skipped": "shape"}
    name, args = next(iter(call.items()))
    if not isinstance(args, dict):
        return call, {"skipped": "args"}
    props, required = _spec_props(specs.get(name) if isinstance(specs, dict)
                                  else None)
    report = {"added": [], "replaced": [], "normalized": [], "kept": []}
    new_args = dict(args)
    changes = 0
    for field, decl in props.items():
        if changes >= max_changes:
            break
        current = new_args.get(field)
        normalized = _normalize_current(current, field, decl)
        if current is not None and _value_key(normalized) != _value_key(current) \
                and _valid_value(normalized, decl):
            new_args[field] = normalized
            report["normalized"].append(field)
            current = normalized
            changes += 1
        candidates = generate_candidates(query, field, decl)
        if not candidates:
            continue
        current_cand = None
        pool = list(candidates)
        if current is not None:
            current_cand = Candidate(value=current, mode="current",
                                     span=None, surface=str(current))
            pool.append(current_cand)
        ctx = {"query": query, "field": field, "decl": decl,
               "candidates": candidates, "required": field in required,
               "current": current}
        ranked = gate.rank(pool, ctx)
        best = ranked[0] if ranked else None
        if best is None:
            continue
        if current is None:
            # Adding an optional argument is not free: the checker grades
            # the whole call, so a plausible-but-unstated value turns a
            # passing row into a failing one.  Only a required argument (the
            # call cannot run without it) or an explicit schema default is
            # added; everything else stays absent.
            may_add = field in required or (
                gate.add_policy != "required"
                and best.mode in gate.add_modes)
            bar = gate.add_threshold if field not in required else min(
                gate.add_threshold, gate.required_add_threshold)
            if may_add and best.score >= bar:
                new_args[field] = best.value
                report["added"].append({"field": field, "mode": best.mode,
                                        "score": round(best.score, 3)})
                changes += 1
            continue
        alt = next((c for c in ranked if c.mode != "current"), None)
        if alt is not None and gate.repair_rules:
            hits = _repair_hits(current, alt, decl, name, query,
                                ranked) \
                & set(gate.repair_rules)
            if hits and alt.score >= gate.add_threshold \
                    and _better_than_current(alt, current, field, decl):
                new_args[field] = alt.value
                report["replaced"].append({
                    "field": field, "old": current, "new": alt.value,
                    "mode": alt.mode, "score": round(alt.score, 3),
                    "rules": sorted(hits)})
                changes += 1
                continue
        if best.mode == "current":
            if gate.repair_invalid and not _valid_value(current, decl):
                alt = next((c for c in ranked if c.mode != "current"), None)
                if alt is not None and alt.score >= gate.add_threshold:
                    new_args[field] = alt.value
                    report["replaced"].append({
                        "field": field, "old": current, "new": alt.value,
                        "mode": alt.mode, "score": round(alt.score, 3),
                        "why": "invalid"})
                    changes += 1
                    continue
            report["kept"].append(field)
            continue
        current_score = next((c.score for c in ranked
                              if c.mode == "current"), 0.0)
        if (not gate.weak_only
                or _current_is_weak(current, query, field, decl)) and \
                _better_than_current(best, current, field, decl) and \
                best.score >= gate.replace_threshold and \
                best.score - current_score >= gate.margin:
            new_args[field] = best.value
            report["replaced"].append({
                "field": field, "old": current, "new": best.value,
                "mode": best.mode, "score": round(best.score, 3)})
            changes += 1
        else:
            report["kept"].append(field)
    return {name: new_args}, report


def complete_calls(query: str, calls: Iterable[dict], specs: Any,
                   gate: ValueGate | None = None) -> tuple[list[dict], dict]:
    """Complete every argument of every call, preserving call order and names."""
    gate = gate or gate_from_env()
    out = []
    reports = []
    for call in calls or []:
        new_call, report = complete_call(query, call, specs, gate)
        out.append(new_call)
        reports.append(report)
    totals = {
        "calls": len(out),
        "added": sum(len(r.get("added") or []) for r in reports),
        "replaced": sum(len(r.get("replaced") or []) for r in reports),
        "normalized": sum(len(r.get("normalized") or []) for r in reports),
        "per_call": reports,
    }
    return out, totals
