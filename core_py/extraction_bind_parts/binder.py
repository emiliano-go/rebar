"""Binding typed spans to declared fields (typed and legacy passes)."""
import os
import re

from core_py.call_plan import typed_binder_on
from core_py.extraction_values import word_number
_field_affinity = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'affinity')
bind_fields = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'bind_fields')
_measure_system = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'measure_system')
_wants_fraction = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.call_binder', 'wants_fraction')
from core_py.extraction_bind_parts.common import _value_fits_base
from core_py.extraction_bind_parts.spans import (_span_candidates,
                                                 typed_candidates)
from core_py.extraction_bind_parts.tags import _accept_kinds, _field_tags


#: Optional-argument pruning is on unless the environment turns it off.
_PRUNE_ENV = "REBAR_BIND_PRUNE"
_PRUNE_DEFAULT = "1"
_PRUNE_ON = ("1", "on", "true")


def _prune_optional():
    """Whether an unmentioned optional figure may be pruned."""
    return (os.environ.get(_PRUNE_ENV, _PRUNE_DEFAULT).strip().lower()
            in _PRUNE_ON)


#: Spans any string field may take when its own name says nothing about the
#: value.  A field with no semantic tag would otherwise never bind at all,
#: which is the common case for a general API's argument names
#: ("controller", "parent", "monitor"): the sentence still states a value.
_GENERIC_ACCEPT = {
    "value": ("code", "joined", "attribute", "title", "enum", "kv", "list",
              "literal", "range_list", "range_obj", "number", "bool"),
    "number": ("number", "year", "unit", "kv", "percent"),
    "boolean": ("bool", "enum"),
    "keyword": ("code", "title", "enum"),
}

#: Kinds a typed reader produced for a meaning, not just a shape: they can
#: stand for an optional argument without the argument's anchor in the text.
_SEMANTIC_KINDS = frozenset({
    "place", "place_city", "place_state", "address", "temporal", "date",
    "time", "month", "party_num", "money", "year", "rating_num",
    "rating_den", "condition", "temperature", "spatial", "cuisine", "venue",
    "service", "series", "topic", "hobby", "artist", "playlist", "owner",
    "bool", "type", "select", "format", "percent", "attribute",
})

#: Field-name words that name one end of a range.
_FROM_WORDS = frozenset({"start", "from", "origin", "source", "begin", "first",
                        "min", "minimum", "lower", "left", "src", "input"})
_TO_WORDS = frozenset({"end", "to", "destination", "target", "last", "finish",
                      "max", "maximum", "upper", "right", "dst", "output"})


def _dedupe(seq):
    out = []
    for item in seq:
        if item not in out:
            out.append(item)
    return out


def bind_typed(engine, t, out, text):
    """Fill empty fields from typed spans, recording refusals as abstentions."""
    fields = [(f, ft) for f, ft in (t.get("fields") or {}).items()
              if "@" in ft]
    if not fields:
        return None
    meta = t.get("field_meta") or {}
    has_schema = isinstance(t.get("parameters"), dict)
    params = (t.get("parameters") or {}) if has_schema else {}
    props = params.get("properties") or {}
    required = {str(x) for x in (params.get("required") or [])}
    if not has_schema:
        # a registry tool with no JSON Schema declares every field it reads.
        required = {f for f, _ft in fields}

    def prop_meta(field):
        """The JSON Schema property behind a field ("arg_x" is reserved x)."""
        m = props.get(field)
        if m is None and str(field).startswith("arg_"):
            m = props.get(str(field)[4:])
        own = meta.get(field) if isinstance(meta, dict) else None
        merged = dict(m or {})
        if isinstance(own, dict):
            merged.update(own)
        return merged

    accept, anchor_of, base_of = {}, {}, {}
    for f, ft in fields:
        base, anchor = ft.split("@", 1)
        pm = prop_meta(f)
        tags = _field_tags(f, base, anchor, pm)
        # an explicit quotation or a declared enum member is what the
        # sentence said, so it is read before a shape-based guess.
        lead = ("enum",)
        if "place" in tags:
            # a typed place ("Boston, MA") is a better location reading than
            # a bare identifier the code reader found inside it ("D.C").
            lead += ("place", "place_city", "place_state", "address")
        lead += ("code",)
        accept[f] = _dedupe(
            lead
            + tuple(_accept_kinds(tags))
            + tuple(_GENERIC_ACCEPT.get(base, ())))
        ntok = set(re.findall(r"[a-z]+", f.lower().replace("_", " ")))
        if ntok & _FROM_WORDS:
            accept[f] = _dedupe(("range_from",) + tuple(accept[f]))
        if ntok & _TO_WORDS:
            accept[f] = _dedupe(("range_to",) + tuple(accept[f]))
        if pm.get("enum"):
            accept[f] = _dedupe(("enum",) + tuple(accept[f]))
        if "unit" in tags and not _measure_system(pm):
            # a unit argument holds the unit itself, not a name that
            # happens to contain it ("Hyderabad in Fahrenheit"); a unit
            # that names a measurement system ("metric") is not a unit word.
            accept[f] = _dedupe(("unit",) + tuple(accept[f]))
        if _wants_fraction(f, anchor):
            # a confidence or a rate is written as a percentage but stored
            # as a fraction: the percent span is its exact reading.
            accept[f] = _dedupe(("percent",) + tuple(accept[f]))
        anchor_of[f] = anchor
        base_of[f] = base

    cands = typed_candidates(text)
    # A declared enum value stated in the sentence is the strongest possible
    # evidence for that field: it is the field's own closed set.
    for f, _ft in fields:
        pm = prop_meta(f)
        for value in pm.get("enum") or ():
            # a plural is the same member: "porters" states "porter".
            tail = r"(?:s|es)?" if str(value).isalpha() else ""
            for m in re.finditer(r"(?<![\w])%s%s(?![\w])"
                                 % (re.escape(str(value)), tail), text, re.I):
                cands.append({"kind": "enum", "value": value,
                              "start": m.start(), "end": m.end(),
                              "score": 3.0, "field": f})

    def compatible(field, cand):
        pm = prop_meta(field)
        if cand.get("kind") == "enum":
            owner = cand.get("field")
            return owner in (None, field) and _value_fits_base(
                cand.get("value"), base_of.get(field), pm)
        if cand.get("kind") in ("kv", "attribute"):
            key = set(re.findall(r"[a-z]+", str(cand.get("key") or "").lower()))
            words = set(re.findall(
                r"[a-z]+", (field + " " + anchor_of.get(field, "")).lower()))
            if key and not (key & words):
                return False
        declared = str(pm.get("type") or "").lower()
        if declared in ("array", "list", "tuple", "object", "dict"):
            # a structured parameter takes a structured candidate: a scalar
            # bound here would be wrapped into a list the request never
            # stated, so it is refused instead.
            return isinstance(cand.get("value"), (list, dict))
        if not _value_fits_base(cand.get("value"), base_of.get(field), pm):
            return False
        if cand.get("kind") == "number":
            val = cand.get("value")
            if "place" in _field_tags(field, base_of.get(field, "value"),
                                      anchor_of.get(field, ""), pm):
                # a location is a name, not a stray figure: "in /08/16"
                # states a date, not a place called 8.
                return False
            if ("date" in field.lower()
                    or base_of.get(field) == "date") \
                    and not (isinstance(val, (int, float))
                             and 1000 <= float(val) <= 2999):
                return False
        if field not in required and base_of.get(field) == "number" \
                and not strong(cand) and not anchor_ok(field, cand):
            # A bare figure is the easiest argument to invent: it is evidence
            # for no parameter in particular.  A numeric optional argument is
            # therefore bound only when the request names it (its anchor or
            # its own name words) or states it as an enum/quotation.
            return False
        return True

    def mentioned(field):
        """Whether the request names this argument or its anchor."""
        words = {w for w in re.findall(r"[a-z]+", field.lower())
                 if len(w) >= 3}
        words |= {w for w in re.findall(
            r"[a-z]+", str(anchor_of.get(field) or "").lower()) if len(w) >= 3}
        return any(re.search(r"\b%s\b" % re.escape(w), text, re.I)
                   for w in words)

    def anchor_ok(field, cand):
        evidence = getattr(engine, "_anchor_evidence", None)
        got = 0.0
        if evidence:
            got = evidence(anchor_of.get(field, ""), text,
                           cand.get("start") or 0, cand.get("end") or 0)
        if got:
            return got
        if mentioned(field):
            # the field's own name is the argument's other spelling
            return 0.5
        # For a field that names one end of a range, the sentence's order is
        # evidence: the first stated value is the source, the last the
        # destination.  It only breaks ties; it never invents a value.
        ntok = set(re.findall(r"[a-z]+", field.lower()))
        pos = (cand.get("start") or 0) / max(1, len(text))
        if ntok & _FROM_WORDS:
            return 0.4 * (1.0 - pos)
        if ntok & _TO_WORDS:
            return 0.4 * pos
        return 0.0

    def strong(cand):
        """Evidence strong enough to correct an earlier guess.

        A declared enum member is the field's own closed set, and a quoted
        or backticked span is the sentence's explicit quotation.  A bare
        capitalized run is not: it is as likely to be another argument's
        value as this field's.
        """
        return (cand.get("kind") == "enum"
                or (cand.get("kind") == "code"
                    and cand.get("src") in ("backtick", "quote")))

    def strong_optional(cand):
        """Evidence that may bind an optional field without its anchor.

        The semantic readers are typed: a venue span is a venue, a party
        number is a party size.  A bare capitalized run or identifier is not
        typed - it is any name - so it needs the field's anchor beside it.
        """
        return strong(cand) or cand.get("kind") in _SEMANTIC_KINDS

    meta_of = {f: prop_meta(f) for f, _ft in fields}

    def field_affinity(field, cand):
        base = base_of.get(field, "value")
        anchor = anchor_of.get(field, "")
        pm = meta_of.get(field) or {}
        return _field_affinity(field, base, anchor, pm, cand,
                               _field_tags(field, base, anchor, pm))

    def grounded(value):
        raw = str(value)
        if re.search(r"(?<![\w.])%s(?![\w])" % re.escape(raw), text):
            return True
        try:
            target = float(value)
        except (TypeError, ValueError):
            return False
        for m in re.finditer(r"[A-Za-z]+(?:[- ][A-Za-z]+)?", text):
            for phrase in (m.group(0), *m.group(0).split()):
                wn = word_number(phrase)
                if wn is not None and float(wn[0]) == target:
                    return True
        return False

    decisions = bind_fields(
        cands, [f for f, _ft in fields], accept,
        required=required,
        existing=out,
        anchor_ok=anchor_ok, compatible=compatible, strong=strong_optional,
        strong_correct=strong,
        affinity_fn=field_affinity,
        base_of=base_of, anchor_of=anchor_of, meta_of=meta_of,
        optional_requires_evidence=True, correct=True, grounded=grounded,
        prune_optional=_prune_optional())

    for field, cand in (decisions.get("bindings") or {}).items():
        out[field] = cand.get("value")
    for corr in decisions.get("corrections") or []:
        # The early heuristics fill a value before the typed pass runs.  The
        # organ only corrects it when the sentence's span is clearly better
        # evidence (its own unit, a place for a location, the source
        # spelling of a name), and every correction is recorded.
        out.setdefault("_bind_overrides", []).append(corr)
    for pruned in decisions.get("pruned") or []:
        out.pop(pruned.get("field"), None)
        out.setdefault("_bind_pruned", []).append(pruned)
    abstained = decisions.get("abstained") or []
    if abstained:
        out.setdefault("_bind_abstained", []).extend(abstained)
    return decisions


def bind_missing(engine, t, out, text):
    """Fill empty anchored fields of a call tool from typed sentence spans."""
    if not text or not t.get("verbs"):
        return
    if typed_binder_on():
        return bind_typed(engine, t, out, text)
    fields = [(f, ft) for f, ft in (t.get("fields") or {}).items()
              if f not in out and "@" in ft]
    if not fields:
        return
    meta = t.get("field_meta") or {}
    cands = _span_candidates(text)
    if not cands:
        return
    used = set()
    for f, ft in fields:
        base, anchor = ft.split("@", 1)
        m = meta.get(f) if isinstance(meta, dict) else None
        tags = _field_tags(f, base, anchor, m)
        kinds = _accept_kinds(tags)
        if not kinds:
            continue
        best = None
        for k, v, s, e, sc, *_extra in cands:
            if k not in kinds:
                continue
            key = (str(v).lower(), s, e)
            rank = (kinds.index(k), -sc, key in used, s)
            if best is None or rank < best[0]:
                best = (rank, v, key)
        if best is not None:
            out[f] = best[1]
            used.add(best[2])
