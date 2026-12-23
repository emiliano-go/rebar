"""Numeric/type helpers and noun-phrase utilities for the readers."""
import re

from core_py.call_plan import _value_fits_base as _base_value_fits
from core_py.extraction_values import _WORD_NUM_START, word_number
from core_py.extraction_bind_parts.lexicons import (_DETERMINERS, _NP_BREAK,
                                                    _NP_CONNECT)


_NUMERIC_WITH_UNIT = re.compile(
    r"^\s*([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)\s*"
    r"(?:[A-Za-z%°µ]+(?:/[A-Za-z0-9²³^]+)?)?\s*$")


def numeric_value(value):
    """The number a value states, or None.

    Ints/floats pass through; a string is read only when it is a figure with
    an optional trailing unit ("10cm" -> 10, "2.5 kg" -> 2.5).  A string that
    carries anything else ("3x^2", "Boston") is not a number.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    m = _NUMERIC_WITH_UNIT.match(str(value))
    if not m:
        return None
    raw = m.group(1)
    if "," in raw and "." not in raw and "e" not in raw.lower() \
            and len(raw.rsplit(",", 1)[-1]) == 3:
        raw = raw.replace(",", "")
    else:
        raw = raw.replace(",", ".")
    num = float(raw)
    return int(num) if num.is_integer() else num


def _value_fits_base(value, base, meta=None):
    """``_base_value_fits`` plus the numeric-with-unit reading.

    The base-type filter is the binder's type contract; a numeric string with
    a trailing unit is a number for that contract (the unit is stripped when
    the value is bound), so it must not be refused here and then silently
    dropped by the caller.
    """
    if base == "number" and not ((meta or {}).get("enum")) \
            and numeric_value(value) is not None:
        return True
    return _base_value_fits(value, base, meta)


def _number_at(s, start):
    """(value, end) for a written or digit number at s[start:], or None."""
    m = re.match(r"\d+(?:\.\d+)?", s[start:])
    if m:
        v = float(m.group(0))
        return (int(v) if v.is_integer() else v, start + m.end())
    m = _WORD_NUM_START.match(s[start:])
    if m:
        wn = word_number(s[start:])
        if wn is not None:
            return (wn[0], start + wn[1])
    return None


def _clean(v):
    return v.strip(" \t,;:!?.").strip()


def _np_before(text, pos, limit=6):
    """The noun phrase ending just before text[pos] (playlist, venue title)."""
    words = []
    for m in reversed(list(re.finditer(r"[^\W_]+(?:['\u2019-][^\W_]+)?|&",
                                      text[:pos]))):
        w = m.group(0)
        if w.lower() in _NP_BREAK:
            break
        if w == "&" or w.lower() in _NP_CONNECT or re.match(r"^\d+$", w):
            words.insert(0, w)
            if len(words) >= limit:
                break
            continue
        words.insert(0, w)
        if len(words) >= limit:
            break
    return " ".join(words), (text.find(words[0], 0, pos) if words else pos)


def _strip_det(phrase):
    """(phrase without a leading determiner, the determiner or '')."""
    toks = phrase.split()
    det = ""
    if toks and re.match(r"^[A-Za-z][\w'-]*'s$", toks[0]):
        # "jerry's Classical Moments": the possessor owns the name, it is
        # not part of it.
        return " ".join(toks[1:]), toks[0]
    while toks and toks[0].lower() in _DETERMINERS | {"under"}:
        det = det or toks[0].lower()
        toks.pop(0)
    return " ".join(toks), det
