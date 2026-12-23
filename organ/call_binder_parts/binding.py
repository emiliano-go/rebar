"""The binder: typed spans reconciled against declared fields."""
import re

from organ.call_binder_parts.affinity import (_value_kind_like, affinity,
                                              value_units)
from organ.call_binder_parts.lexicons import wants_fraction
from organ.call_binder_parts.normalize import normalize_value


# ---------------------------------------------------------------------------
# the binder
# ---------------------------------------------------------------------------

def _key(c):
    return (str(c.get("value", "")).lower(), c.get("start"), c.get("end"))


def _tkey(value):
    """Identity of a value across surfaces: case and trailing punctuation."""
    return re.sub(r"\W+$", "", str(value).strip().lower())


def _date_field(field, base_of):
    return (base_of or {}).get(field) == "date" or "date" in str(field).lower()


def _looks_like_date(value):
    """Whether a value already names a date (ISO, slash, month-day-year)."""
    s = str(value or "").strip()
    if not s or not re.search(r"\d", s):
        return False
    if re.search(r"\d{1,4}[-/.]\d{1,2}(?:[-/.]\d{1,4})?", s):
        return True
    return bool(re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov"
                          r"|dec)[a-z]*\b", s, re.I))


def _extends(current, best):
    """True when the existing value already contains the candidate.

    "Tel Aviv, Israel" extends "Tel Aviv": the shorter span is not better
    evidence, it is a piece of what is already stored.  Only strings are
    compared this way - 10 is not a better reading of 100.
    """
    if not isinstance(current, str):
        return False
    cur = current.strip().lower()
    val = str(best.get("value") or "").strip().lower()
    if not cur or not val or cur == val:
        return False
    return val in cur


#: Ranking weights: affinity and anchor evidence outweigh the reader's own
#: heuristic score; proximity only breaks near-ties.
_RANK_AFFINITY = 4.0
_RANK_PROXIMITY = 6.0
#: Affinity at which a span counts as the field's own, not another's.
_FREE_AFFINITY = 0.8
#: A value another field holds is exchangeable when that field is at least
#: this happy with the swap.
_EXCHANGE_AFFINITY = 0.8
#: An existing value below this affinity is weak enough to be corrected.
_WEAK_CURRENT_AFFINITY = 0.8
#: Affinity a candidate needs before proximity alone may correct a value.
_PROXIMITY_AFFINITY = 0.6
#: Proximity advantage that counts as correction evidence.
_PROXIMITY_EVIDENCE = 0.2
_PROXIMITY_STRONG = 0.4
#: Affinity margin an existing value must lose by to be corrected.
_CORRECTION_MARGIN = 0.6


def bind_fields(candidates, fields, accept, required=(), existing=None,
                anchor_ok=None, compatible=None, strong=None,
                strong_correct=None, affinity_fn=None,
                base_of=None, anchor_of=None, meta_of=None, tags_of=None,
                min_score=1.0, optional_min=2.0,
                optional_requires_evidence=True, correct=True,
                prune_optional=False, grounded=None):
    """Bind typed spans to declared fields, reconciling an existing call.

    Filling follows the original contract: a field takes only an accepted
    kind, a required field uses ``min_score``, an optional one needs its
    anchor beside the span or a self-evident span.  On top of that:

    * an existing value is *corrected* when the sentence has a span that is
      clearly better evidence than the value (a place for a location that
      currently holds a unit word, the source spelling of a name, a figure
      whose unit matches the field while the current one does not);
    * an existing value is *normalized* to the declared type (10cm -> 10,
      "10cm" -> "cm", 95% -> 0.95);
    * optionally, an unmentioned optional argument with no supporting span
      is pruned rather than left as an invented value.

    Returns ``{"bindings": {field: cand}, "corrections": [...],
    "pruned": [...], "abstained": [...]}``.
    """
    required = {str(f) for f in required or ()}
    existing = existing if existing is not None else {}
    base_of = base_of or {}
    anchor_of = anchor_of or {}
    meta_of = meta_of or {}
    tags_of = tags_of or {}
    cands = [dict(c) for c in candidates or ()]
    used = set()
    bindings, corrections, pruned, abstained = {}, [], [], []
    # every value the partial call already states is spoken for: another
    # field's value is not a rival reading of this one, and a field that
    # repeats another field's value is the one that is probably wrong.
    taken = {}
    held = {f: v for f, v in existing.items() if v is not None}
    for f in fields or ():
        v = held.get(f)
        if v is not None:
            taken.setdefault(_tkey(v), set()).add(f)

    def aff(field, cand):
        if affinity_fn is not None:
            return float(affinity_fn(field, cand) or 0.0)
        return affinity(field, base_of.get(field, "value"),
                        anchor_of.get(field, ""), meta_of.get(field) or {},
                        cand, tags_of.get(field) or set())

    def probe(value):
        """A stored value as a candidate, with the unit its span carries.

        An existing value is bare ("20"), but the sentence may state it with
        a unit ("20 kg"): the unit is part of what the value means.
        """
        same = [c for c in cands
                if str(c.get("value")).strip().lower()
                == str(value).strip().lower()]
        if same:
            # the sentence already typed this value ("Los Angeles" is a
            # place): the stored value inherits that kind and unit.
            p = dict(max(same, key=lambda c: float(c.get("score") or 0.0)))
            p["value"] = value
        else:
            p = {"kind": _value_kind_like(value), "value": value}
        return p

    def existing_aff(field, value):
        if _date_field(field, base_of) and _looks_like_date(value):
            # "01-01-2021" is a date even when the sentence words it
            # differently: the argument's meaning is satisfied.
            return 1.0
        a = aff(field, probe(value))
        holders = taken.get(_tkey(value), set()) - {field}
        if holders:
            # the same value in two arguments: one of them is a copy.  The
            # first argument keeps it (the sentence states values in order),
            # the later one is the copy that must find its own span.
            order = {f: i for i, f in enumerate(fields or ())}
            if field in order and any(order.get(f, 1 << 30) < order[field]
                                     for f in holders):
                return min(a, 0.1)
        return a

    def anchor_bonus(field, cand):
        return float(anchor_ok(field, cand) or 0.0) if anchor_ok else 0.0

    def blocked(value):
        """Whether another argument's value may be taken over.

        Only a mutual exchange qualifies: every holder must be at least as
        happy with this field's current value as with the one it holds.
        Swapped figures ("440Hz ... 5 seconds" bound as frequency=5,
        duration=440) qualify; an arbitrary second number does not.
        """
        holders = taken.get(_tkey(value), set()) - {field}
        if not holders:
            return False
        current = held.get(field)
        if current is None:
            return True
        for other in holders:
            if aff(other, probe(current)) < _EXCHANGE_AFFINITY:
                return True
        return False

    def span_of(value):
        """The span the sentence gives a stored value, or None."""
        if value is None:
            return None
        p = probe(value)
        s, e = p.get("start"), p.get("end")
        if isinstance(s, int) and isinstance(e, int) and e > s:
            return (s, e)
        return None

    def proximity(cand):
        """How close a span is to the values this call already states.

        A parallel request states each sub-call in one place: the city next
        to its purchase amount, the weight next to its height.  Distance is
        evidence, not proof, so it only breaks near-ties.
        """
        cs, ce = cand.get("start"), cand.get("end")
        if not isinstance(cs, int) or not isinstance(ce, int):
            return 0.0
        best = 0.0
        for other in fields or ():
            if other == field:
                continue
            sp = span_of(held.get(other))
            if not sp:
                continue
            s, e = sp
            d = 0 if not (ce < s or e < cs) else min(abs(cs - e), abs(s - ce))
            best = max(best, 1.0 / (1.0 + d / 20.0))
        return best

    def prune_worthy(field, current):
        """Whether an existing optional figure is an invention to drop.

        A bare number bound to an optional argument the request never names
        is the easiest argument to invent ("between two charges" filling a
        permittivity).  The sentence has to name the argument or its anchor,
        or declare the value in an enum, for the value to stay.
        """
        if not prune_optional or field in required or current is None:
            return False
        if (meta_of.get(field) or {}).get("enum"):
            return False
        if not isinstance(current, (int, float)) or isinstance(current, bool):
            return False
        if anchor_ok is not None and anchor_ok(
                field, {"start": 0, "end": 0, "value": current}):
            return False
        if any(str(c.get("value")) == str(current) for c in cands):
            # a typed span states this figure: it is grounded even when the
            # argument's own name is not repeated.
            return False
        if grounded is not None and grounded(current):
            return False
        return True

    for field in fields or ():
        kinds = list(accept.get(field) or ())
        if not kinds:
            continue
        pool = [c for c in cands if c.get("kind") in kinds
                and _key(c) not in used
                and not blocked(c.get("value"))
                and (compatible is None or compatible(field, c))]
        current = existing.get(field)
        if current is not None and pool:
            # A candidate nobody else holds and that fits this field is
            # preferred over one that would have to be taken from another
            # argument: 6cm and 10cm are base and height in the order the
            # sentence says them, not whichever unit matches first.
            free = [c for c in pool
                    if not (taken.get(str(c.get("value")).strip().lower(),
                                      set()) - {field})
                    and aff(field, c) >= _FREE_AFFINITY]
            if free:
                pool = free
        if not pool:
            if prune_worthy(field, current):
                pruned.append({"field": field, "value": current,
                               "reason": "unmentioned_optional"})
            else:
                abstained.append({"field": field,
                                  "reason": "no_typed_candidate",
                                  "required": field in required})
            continue

        def rank(c):
            bonus = anchor_bonus(field, c)
            a = aff(field, c)
            return (kinds.index(c["kind"]) if c["kind"] in kinds else 99,
                    -(float(c.get("score") or 0.0) + bonus
                      + _RANK_AFFINITY * a + _RANK_PROXIMITY * proximity(c)),
                    c.get("start") or 0, c.get("end") or 0)

        pool.sort(key=rank)
        best = pool[0]
        if current is not None:
            if ("unit" in (tags_of.get(field) or set())
                    or str(field).lower().endswith("_unit")
                    or str(field).lower() == "unit") \
                    and value_units(current):
                # "km/h" is a unit even though it is not one lexicon word:
                # a stated unit is not replaced by a neighbouring one.
                continue
            best_a = aff(field, best)
            cur_a = existing_aff(field, current)
            same_value = (str(current).strip()
                          == str(best.get("value")).strip())
            same_spelling = (isinstance(current, str)
                             and isinstance(best.get("value"), str)
                             and current.strip().lower()
                             == best["value"].strip().lower()
                             and current != best["value"])
            unit_evidence = (base_of.get(field) == "number"
                             and best_a >= 0.9 and cur_a < 0.5
                             and any(str(c.get("value")) == str(current)
                                     for c in cands))
            percent_evidence = (
                best.get("kind") == "percent"
                and wants_fraction(field, anchor_of.get(field, "")))
            strict = strong_correct if strong_correct is not None else strong
            strong_evidence = bool(
                strict is not None and strict(best)
                and not _extends(current, best)
                and not any(strict(c) for c in cands
                            if str(c.get("value")).strip().lower()
                            == str(current).strip().lower()))
            cur_span = span_of(current)
            prox_best = proximity(best)
            prox_cur = proximity({"start": cur_span[0], "end": cur_span[1]}) \
                if cur_span else 0.0
            prox_evidence = (cur_span is not None
                             and prox_best - prox_cur >= _PROXIMITY_EVIDENCE
                             and aff(field, best) >= _PROXIMITY_AFFINITY
                             and (existing_aff(field, current)
                                  < _WEAK_CURRENT_AFFINITY
                                  or prox_best - prox_cur >= _PROXIMITY_STRONG))
            cur_grounded = any(str(c.get("value")) == str(current)
                               for c in cands)
            margin_ok = (best_a - cur_a >= _CORRECTION_MARGIN
                         and not _extends(current, best)
                         and (cur_grounded
                              or base_of.get(field) != "number"))
            if correct and not same_value and (
                    same_spelling or margin_ok or prox_evidence or
                    unit_evidence or percent_evidence or strong_evidence):
                why = ("source_spelling" if same_spelling else
                       "unit_match" if unit_evidence else
                       "proximity" if prox_evidence else
                       "percent_match" if percent_evidence else
                       "strong_span" if strong_evidence else
                       "typed_evidence")
                corrections.append({"field": field, "from": current,
                                     "to": best.get("value"), "why": why,
                                     "kind": best.get("kind")})
                bindings[field] = best
                used.add(_key(best))
                held[field] = best.get("value")
                taken.get(_tkey(current), set()).discard(field)
                taken.setdefault(_tkey(best.get("value")), set()).add(field)
            else:
                if prune_worthy(field, current):
                    pruned.append({"field": field, "value": current,
                                   "reason": "unmentioned_optional"})
                elif aff(field, best) >= 0.5 or (strong is not None
                                                 and strong(best)):
                    abstained.append({"field": field,
                                      "reason": "kept_existing",
                                      "required": field in required,
                                      "kind": best.get("kind"),
                                      "rejected": best.get("value")})
            continue

        threshold = min_score
        if field not in required \
                and not anchor_bonus(field, best) \
                and not (strong is not None and strong(best)) \
                and aff(field, best) < 0.7:
            threshold = (float("inf") if optional_requires_evidence
                         else optional_min)
        if float(best.get("score") or 0.0) < threshold:
            abstained.append({"field": field, "reason": "low_confidence",
                              "required": field in required,
                              "kind": best.get("kind"),
                              "score": best.get("score"),
                              "rejected": best.get("value")})
            continue
        bindings[field] = best
        used.add(_key(best))
        held[field] = best.get("value")
        taken.setdefault(_tkey(best.get("value")), set()).add(field)

    # a value that is already right in meaning but wrong in surface is
    # normalized even when no span competes with it.
    for field in fields or ():
        if field in bindings or field not in existing:
            continue
        base = base_of.get(field, "value")
        meta = meta_of.get(field) or {}
        norm = normalize_value(field, existing[field], base,
                               anchor_of.get(field, ""), meta)
        if norm != existing[field]:
            corrections.append({"field": field, "from": existing[field],
                                 "to": norm, "why": "normalized"})
            bindings[field] = {"kind": "normalized", "value": norm,
                               "start": 0, "end": 0, "score": 0.0}
    # and a bound candidate is normalized to the argument's declared type:
    # "10cm" is 10 for an integer, "10cm" is "cm" for a unit.
    for field, cand in list(bindings.items()):
        base = base_of.get(field, "value")
        meta = meta_of.get(field) or {}
        norm = normalize_value(field, cand.get("value"), base,
                               anchor_of.get(field, ""), meta)
        if norm != cand.get("value"):
            corrections.append({"field": field, "from": cand.get("value"),
                                 "to": norm, "why": "normalized"})
            fixed = dict(cand)
            fixed["value"] = norm
            bindings[field] = fixed
    return {"bindings": bindings, "corrections": corrections,
            "pruned": pruned, "abstained": abstained}


def bind_arguments(query, fields, parameters, partial=None, anchor_ok=None,
                   tags_of=None):
    """Bind a query's spans to a tool's declared parameters.

    ``fields`` is the registry field map (``{"name": "base@anchor"}``),
    ``parameters`` the tool's JSON Schema, ``partial`` the arguments already
    planned.  This is the self-contained entry point an external harness can
    call; it reads spans with the extraction module and applies the same
    policy as the in-pipeline pass.
    """
    from core_py import extraction_bind as _eb

    t = {"fields": fields, "parameters": parameters,
         "field_meta": {}, "verbs": {"create": ["use"]}}
    out = dict(partial or {})
    _eb.bind_typed(_NullEngine(), t, out, query)
    return {k: v for k, v in out.items() if not k.startswith("_")}


class _NullEngine:
    """The binder's anchor evidence is optional; this engine has none."""

    _anchor_evidence = None
