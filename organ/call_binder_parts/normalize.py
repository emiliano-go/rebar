"""Normalization of a bound value to the argument's declared type."""
import ast
import json
import re

from organ.call_binder_parts.lexicons import wants_fraction
from organ.call_binder_parts.numbers import _NUMBER_RE, number_value


# ---------------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------------

def _strip_number_prefix(value):
    m = re.match(r"^\s*[-+]?\d+(?:[.,]\d+)?\s*([A-Za-z%°µ]+.*)$", str(value))
    return m.group(1).strip() if m else value


def normalize_value(field, value, base, anchor="", meta=None):
    """The value as the argument's declared type: 10cm -> 10 for a number,
    "10cm" -> "cm" for a unit, 95% -> 0.95 for a fraction."""
    meta = meta or {}
    declared = str(meta.get("type") or "").lower()
    if base == "number" or declared in ("integer", "number", "float"):
        num = number_value(value)
        if num is None:
            # a figure written with its unit is still the number: the unit
            # belongs to the sentence, not to the argument.
            m = _NUMBER_RE.match(str(value).strip())
            if m and m.end() < len(str(value).strip()):
                num = number_value(m.group(0))
        if num is not None:
            if wants_fraction(field, anchor) and \
                    str(value).strip().endswith("%"):
                return num / 100.0
            return num
        frac = str(value).strip()
        if frac.endswith("%"):
            num = number_value(frac[:-1])
            if num is not None:
                return num / 100.0 if wants_fraction(field, anchor) else num
        return value
    if base == "boolean" or declared == "boolean":
        if isinstance(value, bool):
            return value
        low = str(value).strip().lower()
        if low in ("true", "yes", "on"):
            return True
        if low in ("false", "no", "off"):
            return False
        return value
    if str(field).lower().endswith("unit") or str(field).lower() == "unit":
        return _strip_number_prefix(value)
    if declared in ("array", "list", "tuple"):
        items = meta.get("items") or {}
        if isinstance(value, list):
            if str(items.get("type")).lower() in ("array", "list") \
                    and value and not isinstance(value[0], (list, dict)):
                # the schema says array of arrays and the sentence stated a
                # flat run: one inner array is the declared shape.
                return [value]
            return value
        parsed = _parse_literal(value)
        if isinstance(parsed, list):
            return parsed
        return value
    if declared in ("object", "dict"):
        if isinstance(value, dict):
            return value
        parsed = _parse_literal(value)
        if isinstance(parsed, dict):
            return parsed
        return value
    return value


def _parse_literal(value):
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except ValueError:
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
