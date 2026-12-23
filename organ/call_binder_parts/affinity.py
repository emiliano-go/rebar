"""Field/value affinity: the field-specific half of candidate ranking."""
import re

from organ.call_binder_parts.lexicons import (field_family, measure_system,
                                              unit_family, wants_fraction)


# ---------------------------------------------------------------------------
# value affinity
# ---------------------------------------------------------------------------

def value_units(value):
    """Unit families a value states: "600 seconds" -> {'time'}."""
    fam = set()
    for w in re.findall(r"[A-Za-z%µ°]+", str(value or "")):
        f = unit_family(w)
        if f:
            fam.add(f)
    if str(value or "").strip().endswith("%"):
        fam.add("percent")
    return fam


def _value_kind_like(value):
    """A coarse kind for an already-bound value, for affinity scoring."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, (list, dict)):
        return "literal"
    s = str(value or "")
    if re.search(r"\d", s):
        return "number"
    return "value"


def affinity(field, base, anchor, meta, cand, tags=None):
    """0..1 evidence that ``cand`` is what ``field`` asks for.

    This is the field-specific part of ranking: a time argument takes the
    figure whose unit is seconds, not the one next to it; a location takes a
    place, not a unit word; a fraction field takes "95%" as 0.95.
    """
    tags = tags or set()
    value = cand.get("value")
    kind = cand.get("kind") or ""
    unit = cand.get("unit") or ""
    fam = field_family(field, anchor)
    got = unit_family(unit) if unit else None
    if got is None and isinstance(value, str):
        units = value_units(value)
        got = next(iter(units)) if len(units) == 1 else None
    want = fam
    if want == "time" and cand.get("clock"):
        # "5 pm" is a time even though it carries no unit word.
        return 1.0
    if want and got:
        if want == got:
            return 1.0
        if {want, got} <= {"length", "speed"} or {want, got} <= {"percent",
                                                               "money"}:
            return 0.6
        return 0.0
    if "place" in tags:
        if kind in ("place", "place_city", "place_state", "address"):
            conf = min(1.0, float(cand.get("score") or 0.0) / 3.0)
            return 0.5 + 0.5 * conf
        if kind in ("unit", "temporal", "month", "number", "percent") \
                or re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?",
                                str(value).strip()):
            # a figure is not a place, whatever span shape it came in
            # ("67813" is also a quoted code span).
            return 0.0
    if kind in ("place", "address") and want in (None, "length"):
        if "place" in tags:
            return 1.0 if want != "length" else 0.4
        if not tags:
            return 0.5
        return 0.2
    if not measure_system(meta) and ("unit" in tags
                               or str(field).lower().endswith("_unit")
                               or str(field).lower() == "unit"):
        if kind == "unit":
            return 0.9 if cand.get("for_number") is not None else 0.5
        if isinstance(value, str) and unit_family(value):
            return 0.8
        if isinstance(value, str) and re.match(r"^\d", value):
            return 0.0
    if kind == "percent":
        return 1.0 if wants_fraction(field, anchor) else 0.4
    if wants_fraction(field, anchor) and kind == "number":
        return 0.5
    declared = str((meta or {}).get("type") or "").lower()
    if declared in ("array", "list", "tuple") and isinstance(value, list):
        return 1.0
    if declared in ("object", "dict") and isinstance(value, dict):
        return 1.0
    date_field = base == "date" or "date" in str(field).lower()
    if date_field:
        if kind in ("date", "temporal") and re.search(r"\d", str(value)):
            return 1.0
        if kind in ("month", "temporal"):
            return 0.2
    if kind in ("temporal", "month") and "temporal" in tags:
        return 1.0
    if kind == "month" and "month" in str(field).lower():
        return 1.0
    if kind == "format" and "type" in tags:
        return 0.8
    if kind == "attribute":
        key = set(re.findall(r"[a-z]+",
                             str(cand.get("key") or "").lower()))
        own = set(re.findall(r"[a-z]+",
                             (str(field) + " " + str(anchor)).lower()))
        return 1.0 if key and key & own else 0.2
    if kind == "joined":
        return 0.7
    if kind == "literal":
        return 0.8
    return 0.3
