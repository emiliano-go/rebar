"""Value completion organ: finish an argument the pointer cannot copy.

Why this exists
---------------
The call binder copies values out of the request.  On BFCL a large share of
gold arguments has no literal alternative in the turn (about half of simple,
46% of multiple, 62% of live_multiple), and those are exactly the arguments a
copy-only path cannot produce: dates written as prose, numbers written as
words or with a unit, booleans stated as polarity, enum spellings, lists and
nested objects assembled from several mentions, and schema defaults for an
argument the request leaves implicit.

This organ is the completion half.  For one argument it generates typed
candidates from the request and the parameter's own schema:

* ``date`` / ``time`` / ``datetime`` - month-name, ordinal, slash and ISO
  forms, normalised to the format the schema asks for;
* ``number`` - digit and word numerals, magnitudes, currency, percent (the
  figure and the fraction), and unit conversion when the schema names the
  target unit;
* ``boolean`` - explicit truth words and polarity, with negation scope;
* ``enum`` - explicit ``enum`` values, and values the description quotes;
* ``list`` - bracketed literals, quoted runs and anchored enumerations,
  each item coerced by ``items``;
* ``object`` - JSON/brace literals and anchored ``field: value`` pairs;
* ``default`` - the declared default when the request says nothing.

A candidate is never trusted just because it was generated.  ``ValueGate``
scores it from features that are visible at inference (schema agreement,
grounding in the request, distance to the argument's anchor, ambiguity,
description cues) and ``complete_calls`` only keeps a candidate above the
gate, never removes an argument, never renames a call and never changes the
call count.  That is the zero-loss contract: an argument the binder already
bound is only touched when the gate says the new value is strictly better.

The gate weights are learned by ``training/train_value_completion.py`` from
Savant/open schema pairs (never BFCL eval rows; ``training.eval_guard``
enforces that boundary) and stored as JSON.  Without that file the organ uses
its conservative built-in weights, so it still runs.

Public API
----------
``generate_candidates(query, field, decl)``
    Every typed candidate for one argument, best first by heuristic.
``ValueGate`` / ``gate_from_env()``
    The learned (or built-in) scorer and its thresholds.
``complete_call(query, call, specs, gate)``
    One call dictionary completed in place-safe fashion (returns a copy and
    a report).
``complete_calls(query, calls, specs, gate)``
    The harness entry point: a list of calls in, a list of calls out.

Opt-in: ``REBAR_VALUE_COMPLETION=1`` (the BFCL harness wires it).  The organ
itself is a library: callers decide when to run it.
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
from dataclasses import dataclass, field as dc_field
from typing import Any, Iterable, Sequence

from organ.call_binder import (  # reuse the binder's general lexicons
    literal_spans,
    month_spans,
    number_value,
    unit_family,
)

# ---------------------------------------------------------------------------
# schema helpers
# ---------------------------------------------------------------------------

_STRING_TYPES = {"str", "string", "text", "char", "character", "enum", "keyword"}
_NUMBER_TYPES = {"number", "float", "double", "decimal", "int", "integer",
                 "long", "short", "byte", "bigint", "uint", "usize", "isize",
                 "i32", "i64", "u32", "u64", "f32", "f64"}
_BOOL_TYPES = {"bool", "boolean"}
_ARRAY_TYPES = {"array", "list", "tuple", "set", "arraylist", "sequence"}
_OBJECT_TYPES = {"object", "dict", "map", "hashmap", "json", "record"}

_FRACTION_WORDS = {"probability", "confidence", "ratio", "fraction", "rate",
                   "p_value", "significance", "alpha", "share"}


def _type_of(decl: Any) -> str:
    decl = decl if isinstance(decl, dict) else {}
    typ = decl.get("type")
    if isinstance(typ, (list, tuple)):
        typ = typ[0] if typ else ""
    return str(typ or "").strip().lower()


def _family(decl: Any) -> str:
    typ = _type_of(decl)
    if typ in _BOOL_TYPES:
        return "boolean"
    if typ in _NUMBER_TYPES:
        return "integer" if ("int" in typ or typ in (
            "long", "short", "byte", "usize", "isize", "i32", "i64",
            "u32", "u64")) else "number"
    if typ in _ARRAY_TYPES:
        return "array"
    if typ in _OBJECT_TYPES:
        return "object"
    if typ in _STRING_TYPES:
        return "string"
    if typ:
        return "other"
    return "any"


def _items_of(decl: Any) -> dict:
    items = (decl or {}).get("items") if isinstance(decl, dict) else None
    return items if isinstance(items, dict) else {}


def _props_of(decl: Any) -> dict:
    props = (decl or {}).get("properties") if isinstance(decl, dict) else None
    return props if isinstance(props, dict) else {}


def _required_of(decl: Any) -> list[str]:
    req = (decl or {}).get("required") if isinstance(decl, dict) else None
    return [str(x) for x in req] if isinstance(req, list) else []


def _decl_text(field: str, decl: Any) -> str:
    decl = decl if isinstance(decl, dict) else {}
    bits = [str(field or "").replace("_", " ")]
    for key in ("description", "title", "format"):
        if decl.get(key):
            bits.append(str(decl[key]))
    return " ".join(bits).lower()


def _words(text: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _field_words(field: str) -> list[str]:
    words = _words(str(field or "").replace("_", " "))
    return [w for w in words if len(w) > 1]


def wants_fraction(field: str, decl: Any) -> bool:
    """True when the argument stores a fraction (0.95), not a percent (95)."""
    words = set(_words(_decl_text(field, decl)))
    if words & {"percentage", "percent", "pct"}:
        return False
    return bool(words & _FRACTION_WORDS)


def _looks_temporal(field: str, decl: Any) -> bool:
    text = _decl_text(field, decl)
    return bool(re.search(
        r"\b(date|time|datetime|timestamp|day|month|year|deadline|schedule"
        r"|when|duration|period|start|end|until|since|epoch)\b", text))


def _looks_money(field: str, decl: Any) -> bool:
    return bool(re.search(r"\b(price|cost|amount|budget|fee|salary|money"
                          r"|payment|total|revenue|income|spent|balance"
                          r"|currency)\b", _decl_text(field, decl)))


# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------

@dataclass
class Candidate:
    """One possible value for one argument, with the evidence behind it."""

    value: Any
    mode: str
    span: tuple[int, int] | None = None
    surface: str = ""
    score: float = 0.0
    meta: dict = dc_field(default_factory=dict)

    def key(self) -> str:
        return _value_key(self.value)


def _value_key(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        return repr(value)


def _valid_value(value: Any, decl: Any) -> bool:
    """Schema-shaped validation of one candidate (type, enum, required keys)."""
    if value is None:
        return False
    decl = decl if isinstance(decl, dict) else {}
    family = _family(decl)
    if family == "boolean":
        return isinstance(value, bool)
    if family in ("number", "integer"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if family == "array":
        return isinstance(value, (list, tuple))
    if family == "object":
        return isinstance(value, dict)
    if family == "string":
        return isinstance(value, str)
    return True


def _enum_values(decl: Any) -> list:
    enum = (decl or {}).get("enum") if isinstance(decl, dict) else None
    return list(enum) if isinstance(enum, list) and enum else []


def _description_enum(decl: Any) -> list[str]:
    """Quoted choices a description names: "can be 'list' or 'dictionary'".

    Only quoted words are taken, so ordinary prose never invents an enum.
    """
    decl = decl if isinstance(decl, dict) else {}
    text = str(decl.get("description") or "")
    out: list[str] = []
    for match in re.finditer(r"['\"]([^'\"]{1,40})['\"]", text):
        word = match.group(1).strip()
        if word and word.lower() not in {x.lower() for x in out}:
            out.append(word)
    for match in re.finditer(
            r"\b(?:one of|either|options? (?:are|is)|values? (?:are|is))\s*:?\s*"
            r"([^.;]{1,120})", text, re.I):
        for part in re.split(r",|\bor\b|\band\b", match.group(1)):
            word = part.strip().strip("'\" ")
            if re.fullmatch(r"[A-Za-z][\w -]{0,30}", word) and \
                    word.lower() not in {x.lower() for x in out}:
                out.append(word)
    return out[:12]


def _enum_cues(decl: Any) -> dict[str, set[str]]:
    """Description words attached to one enum choice: 'metric' for Celsius."""
    decl = decl if isinstance(decl, dict) else {}
    text = str(decl.get("description") or "")
    cues: dict[str, set[str]] = {}
    for match in re.finditer(
            r"['\"]([^'\"]{1,40})['\"]\s*(?:for|means|is|refers to|:)\s*"
            r"([^,;.)]{1,60})", text, re.I):
        item = match.group(1).strip().lower()
        words = {w for w in _words(match.group(2)) if len(w) > 2}
        cues.setdefault(item, set()).update(words)
    return cues


#: Scale words that name the same end of a common axis.  Kept tiny and
#: general: a temperature scale is the only domain-specific pair.
_ENUM_HINTS = {
    "celsius": {"metric", "centigrade"},
    "fahrenheit": {"imperial", "us", "customary"},
    "kelvin": {"standard", "scientific", "absolute"},
    "metric": {"celsius"},
    "imperial": {"fahrenheit"},
}
_HIGH_WORDS = {"highest", "high", "maximum", "max", "most", "greatest",
               "largest", "top", "last", "critical"}
_LOW_WORDS = {"lowest", "low", "minimum", "min", "least", "mildest",
              "smallest", "bottom", "first", "trivial"}


def _ordinal_enum_candidates(text: str, choices: Sequence[Any]) -> list[Candidate]:
    """Map 'the most severe level' onto the end of an ordered enum."""
    values = [c for c in choices if isinstance(c, str)]
    if len(values) < 2 or len(values) != len(choices):
        return []
    words = set(_words(text))
    position = None
    if words & _LOW_WORDS:
        position = 0
    elif words & _HIGH_WORDS:
        position = -1
    if position is None:
        return []
    for m in re.finditer(r"\b(?:second|third|fourth)\s+"
                         r"(?:highest|most|lowest|least)\b", text, re.I):
        step = {"second": 1, "third": 2, "fourth": 3}[
            m.group(0).split()[0].lower()]
        position = (-1 - step) if re.search(r"highest|most", m.group(0),
                                            re.I) else step
    choice = values[position]
    return [Candidate(value=choice, mode="enum", span=None, surface=choice,
                      score=0.7, meta={"choice": choice,
                                       "ordinal": position})]


# ---------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------

_SMALL_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALE_NUMBERS = {
    "hundred": 100, "thousand": 1_000, "million": 1_000_000,
    "billion": 1_000_000_000, "trillion": 1_000_000_000_000,
}
_NUMBER_WORDS = set(_SMALL_NUMBERS) | set(_SCALE_NUMBERS) | {"and"}
_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12,
}


def _words_to_number(tokens: Sequence[str]) -> tuple[float | None, int]:
    """Parse a leading English numeral; return (value, tokens consumed)."""
    total = 0.0
    current = 0.0
    seen = False
    used = 0
    for i, raw in enumerate(tokens):
        tok = raw.lower()
        if tok in _SMALL_NUMBERS:
            current += _SMALL_NUMBERS[tok]
            seen = True
        elif tok == "hundred":
            current = max(1.0, current) * 100
            seen = True
        elif tok in _SCALE_NUMBERS:
            total += max(1.0, current) * _SCALE_NUMBERS[tok]
            current = 0.0
            seen = True
        elif tok == "and" and seen:
            # "one hundred and five": keep only between number words
            nxt = tokens[i + 1].lower() if i + 1 < len(tokens) else ""
            if nxt not in _SMALL_NUMBERS and nxt not in _SCALE_NUMBERS:
                break
        elif tok in _ORDINAL_WORDS and not seen:
            current += _ORDINAL_WORDS[tok]
            seen = True
        else:
            break
        used = i + 1
    if not seen:
        return None, 0
    return total + current, used


def _number_mentions(text: str) -> list[dict]:
    """Digit and word numerals with their spans and any attached marker."""
    out: list[dict] = []
    # digit numerals, with an optional currency/percent/magnitude marker
    pat = re.compile(
        r"(?P<cur>[$€£¥]|usd|eur|gbp|jpy|inr)?\s*"
        r"(?P<num>[-+]?\d+(?:,\d{3})*(?:\.\d+)?)"
        r"(?P<magnitude>\s*(?:k|m|b|bn|million|billion|thousand)\b)?"
        r"(?P<pct>\s*%|\s*(?:percent|pct)\b)?"
        r"(?P<unit>\s*(?:[a-zA-Z°µ/]+))?", re.I)
    for m in pat.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            num = float(raw)
        except ValueError:
            continue
        magnitude = (m.group("magnitude") or "").strip().lower()
        scale = {"k": 1e3, "m": 1e6, "mm": 1e6, "b": 1e9, "bn": 1e9,
                 "million": 1e6, "billion": 1e9,
                 "thousand": 1e3}.get(magnitude)
        if scale:
            num *= scale
        unit = (m.group("unit") or "").strip()
        if unit.lower() in {"th", "st", "nd", "rd"}:
            unit = ""
        out.append({
            "value": num, "start": m.start("num"), "end": m.end(),
            "kind": "digit", "currency": (m.group("cur") or "").strip(),
            "percent": bool(m.group("pct")), "unit": unit,
            "magnitude": bool(scale), "surface": m.group(0).strip(),
        })
    # word numerals
    tokens = list(re.finditer(r"[A-Za-z]+(?:-[A-Za-z]+)?", text))
    i = 0
    while i < len(tokens):
        words = [t.group(0).lower().replace("-", " ") for t in tokens[i:]]
        flat = " ".join(words).split()
        value, used = _words_to_number(flat)
        if value is not None and used >= 1:
            # re-walk the token stream for the consumed words
            consumed = 0
            j = i
            while j < len(tokens) and consumed < used:
                consumed += len(tokens[j].group(0).replace("-", " ").split())
                j += 1
            start = tokens[i].start()
            end = tokens[j - 1].end()
            out.append({"value": value, "start": start, "end": end,
                        "kind": "word", "currency": "", "percent": False,
                        "unit": "", "magnitude": True,
                        "surface": text[start:end]})
            i = j
            continue
        i += 1
    out.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
    return out


_CONVERSIONS = {
    # (source family, source unit): (target unit, factor)
    ("length", "km"): ("m", 1000.0), ("length", "kilometer"): ("m", 1000.0),
    ("length", "kilometers"): ("m", 1000.0),
    ("length", "cm"): ("m", 0.01), ("length", "centimeter"): ("m", 0.01),
    ("length", "centimeters"): ("m", 0.01),
    ("length", "mm"): ("m", 0.001), ("length", "millimeter"): ("m", 0.001),
    ("length", "millimeters"): ("m", 0.001),
    ("length", "mi"): ("m", 1609.344), ("length", "mile"): ("m", 1609.344),
    ("length", "miles"): ("m", 1609.344),
    ("length", "ft"): ("m", 0.3048), ("length", "feet"): ("m", 0.3048),
    ("length", "in"): ("m", 0.0254), ("length", "inch"): ("m", 0.0254),
    ("length", "inches"): ("m", 0.0254),
    ("mass", "kg"): ("g", 1000.0), ("mass", "g"): ("kg", 0.001),
    ("mass", "lb"): ("kg", 0.45359237), ("mass", "lbs"): ("kg", 0.45359237),
    ("mass", "pounds"): ("kg", 0.45359237),
    ("time", "min"): ("s", 60.0), ("time", "minutes"): ("s", 60.0),
    ("time", "minute"): ("s", 60.0), ("time", "hours"): ("s", 3600.0),
    ("time", "hour"): ("s", 3600.0), ("time", "h"): ("s", 3600.0),
}


def _target_unit(field: str, decl: Any) -> str | None:
    text = _decl_text(field, decl)
    match = re.search(r"\bin\s+([a-zA-Z]+)\b", text)
    if match and unit_family(match.group(1)):
        return match.group(1).lower()
    return None


def _canon_unit(word: str) -> str:
    """A unit spelling the lexicons and conversion table share."""
    text = str(word or "").strip().lower().rstrip(".")
    if text and unit_family(text) is None and text.endswith("s"):
        text = text[:-1]
    return text.replace("metre", "meter").replace("litre", "liter")


def _number_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    family = _family(decl)
    out: list[Candidate] = []
    for mention in _number_mentions(text):
        value = mention["value"]
        base = {"span": (mention["start"], mention["end"]),
                "surface": mention["surface"]}
        variants: list[tuple[Any, str, dict]] = []
        target = _target_unit(field, decl)
        unit_word = _canon_unit(mention["unit"]) if mention["unit"] else ""
        source_family = unit_family(unit_word) if unit_word else None
        if target and source_family:
            conv = _CONVERSIONS.get((source_family, unit_word))
            if conv and unit_family(conv[0]) == unit_family(target):
                variants.append((value * conv[1], "unit_convert",
                                 {"factor": conv[1], "unit": conv[0]}))
        if mention["percent"]:
            variants.append((value, "percent", {"fraction": False}))
            variants.append((value / 100.0, "percent", {"fraction": True}))
        elif mention["currency"]:
            variants.append((value, "currency", {"symbol": mention["currency"]}))
            code = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY",
                    "usd": "USD", "eur": "EUR", "gbp": "GBP", "jpy": "JPY",
                    "inr": "INR"}.get(mention["currency"].lower())
            if code and re.search(r"currency|code|iso", _decl_text(field, decl)):
                variants.append((code, "currency_code", {}))
        else:
            variants.append((value, "number", {}))
        for variant, mode, extra in variants:
            if family == "integer":
                if isinstance(variant, str):
                    continue
                if float(variant).is_integer():
                    variant = int(round(variant))
                elif mode == "number":
                    variant = int(round(variant))
                else:
                    continue
            elif family == "number" and not isinstance(variant, str) \
                    and float(variant).is_integer():
                variant = int(variant)
            cand = Candidate(value=variant, mode=mode, score=1.0, meta={
                **base, **extra, "kind": mention["kind"],
                "unit": mention["unit"], "magnitude": mention["magnitude"],
            })
            cand.meta["span"] = base["span"]
            out.append(cand)
    return out


def _first_number(text: str) -> float | None:
    mentions = _number_mentions(text)
    return mentions[0]["value"] if mentions else None


_OP_WORDS = {
    "sum": lambda a, b: a + b, "total": lambda a, b: a + b,
    "difference": lambda a, b: a - b,
    "product": lambda a, b: a * b, "quotient": lambda a, b: a / b,
}


def _arithmetic_mentions(text: str) -> list[Candidate]:
    """A value the sentence states as an expression: 'sum of 3 and 4'."""
    out: list[Candidate] = []

    def add(value, start, end, surface):
        if value is None:
            return
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        out.append(Candidate(value=value, mode="arithmetic",
                             span=(start, end), surface=surface, score=0.9,
                             meta={}))

    for m in re.finditer(
            r"\b(?P<op>sum|total|difference|product|quotient)\s+"
            r"(?:of|between)\s+(?P<a>[^,;.]{1,60}?)\s+and\s+"
            r"(?P<b>[^,;.]{1,60})", text, re.I):
        a, b = _first_number(m.group("a")), _first_number(m.group("b"))
        if a is None or b is None:
            continue
        fn = _OP_WORDS[m.group("op").lower()]
        add(fn(a, b), m.start(), m.end(), m.group(0))
    for m in re.finditer(
            r"(?P<a>[-+]?\d+(?:\.\d+)?)\s+"
            r"(?P<op>plus|minus|times|multiplied by|divided by)\s+"
            r"(?P<b>[-+]?\d+(?:\.\d+)?)", text, re.I):
        a, b = float(m.group("a")), float(m.group("b"))
        op = m.group("op").lower()
        value = {"plus": a + b, "minus": a - b, "times": a * b,
                 "multiplied by": a * b,
                 "divided by": (a / b if b else None)}[op]
        add(value, m.start(), m.end(), m.group(0))
    for m in re.finditer(
            r"\b(?P<op>half|twice|double|triple)\s+(?:of\s+)?"
            r"(?P<a>[-+]?\d+(?:\.\d+)?)", text, re.I):
        a = float(m.group("a"))
        value = {"half": a / 2, "twice": a * 2, "double": a * 2,
                 "triple": a * 3}[m.group("op").lower()]
        add(value, m.start(), m.end(), m.group(0))
    for m in re.finditer(
            r"(?P<a>[-+]?\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+"
            r"(?P<b>[-+]?\d+(?:\.\d+)?)", text, re.I):
        add(float(m.group("a")) / 100.0 * float(m.group("b")),
            m.start(), m.end(), m.group(0))
    for m in re.finditer(r"\bsquare\s+root\s+of\s+(?P<a>\d+(?:\.\d+)?)",
                         text, re.I):
        add(math.sqrt(float(m.group("a"))), m.start(), m.end(), m.group(0))
    for m in re.finditer(
            r"\b(?P<op>average|mean|median|min(?:imum)?|max(?:imum)?)\s+of\s+"
            r"(?P<items>[^.;]{1,100})", text, re.I):
        values = [x["value"] for x in _number_mentions(m.group("items"))]
        if len(values) < 2:
            continue
        op = m.group("op").lower()
        if op in ("average", "mean"):
            value = sum(values) / len(values)
        elif op == "median":
            ordered = sorted(values)
            mid = len(ordered) // 2
            value = ordered[mid] if len(ordered) % 2 else (
                ordered[mid - 1] + ordered[mid]) / 2
        elif op.startswith("min"):
            value = min(values)
        else:
            value = max(values)
        add(value, m.start(), m.end(), m.group(0))
    return out


def _range_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    """'the numbers from two to twenty-seven, counting up by five'."""
    out: list[Candidate] = []
    for m in re.finditer(
            r"\b(?:numbers?|values?|integers?|from)\s+"
            r"(?P<a>[^,;.]{1,40}?)\s+to\s+(?P<b>[^,;.]{1,40}?)"
            r"(?:\s*,?\s*(?:counting\s+)?(?:up|down)?\s*(?:by|step(?:ping)?"
            r"(?:\s+by)?)\s*(?P<step>[^,;.]{1,30}))?(?=$|[,;.])", text, re.I):
        a, b = _first_number(m.group("a")), _first_number(m.group("b"))
        if a is None or b is None:
            continue
        step = _first_number(m.group("step")) if m.group("step") else None
        step = abs(step) if step else (1 if b >= a else -1)
        if b < a:
            step = -step
        if step == 0 or abs(b - a) / abs(step) > 100:
            continue
        values = []
        value = a
        while (step > 0 and value <= b + 1e-9) or \
                (step < 0 and value >= b - 1e-9):
            values.append(int(value) if float(value).is_integer() else value)
            value += step
        if len(values) >= 2:
            out.append(Candidate(value=values, mode="range",
                                 span=(m.start(), m.end()),
                                 surface=m.group(0), score=1.0,
                                 meta={"n": len(values)}))
    return out


# ---------------------------------------------------------------------------
# dates and times
# ---------------------------------------------------------------------------

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7,
    "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WEEKDAYS = ("monday|tuesday|wednesday|thursday|friday|saturday|sunday"
             "|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun")


def _two_digit_year(year: int) -> int:
    if year >= 100:
        return year
    return 2000 + year if year < 50 else 1900 + year


def _date_mentions(text: str) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple[int, int]] = set()

    def add(year, month, day, start, end, surface):
        if not (1 <= month <= 12 and 1 <= day <= 31):
            return
        if year is not None:
            year = _two_digit_year(int(year))
        key = (start, end)
        if key in seen:
            return
        seen.add(key)
        out.append({"year": year, "month": month, "day": day,
                    "start": start, "end": end, "surface": surface})

    # ISO / slash numeric forms first (they carry the order explicitly)
    for m in re.finditer(
            r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b", text):
        add(m.group("y"), int(m.group("m")), int(m.group("d")),
            m.start(), m.end(), m.group(0))
    for m in re.finditer(
            r"\b(?P<a>\d{1,2})/(?P<b>\d{1,2})/(?P<y>\d{2,4})\b", text):
        a, b = int(m.group("a")), int(m.group("b"))
        # day/month order when the first number cannot be a month
        month, day = (b, a) if a > 12 else (a, b)
        add(m.group("y"), month, day, m.start(), m.end(), m.group(0))
    # ordinal day of a year: "the 333rd day of 2022"
    for m in re.finditer(
            r"\b(?P<d>\d{1,3})(?:st|nd|rd|th)?\s+day\s+of\s+(?P<y>\d{4})\b",
            text, re.I):
        import datetime as _dt
        day_of_year = int(m.group("d"))
        year = int(m.group("y"))
        if 1 <= day_of_year <= 366:
            day = _dt.date(year, 1, 1) + _dt.timedelta(days=day_of_year - 1)
            add(year, day.month, day.day, m.start(), m.end(), m.group(0))
    # month-name forms: "September 29, 2028", "29th of September, 2028"
    month_first = re.compile(
        r"\b(?P<mon>%s)\.?\s+(?P<d>\d{1,2})(?:st|nd|rd|th)?"
        r"(?:\s*,?\s*(?P<y>\d{4}))?" % _MONTH_RE, re.I)
    day_first = re.compile(
        r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>%s)\.?"
        r"(?:\s*,?\s*(?P<y>\d{4}))?" % _MONTH_RE, re.I)
    for pattern in (month_first, day_first):
        for m in pattern.finditer(text):
            add(m.group("y"), _MONTHS[m.group("mon").lower()],
                int(m.group("d")), m.start(), m.end(), m.group(0))
    # month alone: a month field takes it, a date needs a day
    for m in month_spans(text):
        _kind, surface, start, end, _score = m
        if (start, end) not in seen:
            seen.add((start, end))
            out.append({"year": None, "month": _MONTHS[surface.lower()],
                        "day": None, "start": start, "end": end,
                        "surface": surface})
    out.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
    return out


def _time_mentions(text: str) -> list[dict]:
    out: list[dict] = []
    for m in re.finditer(
            r"\b(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*"
            r"(?P<ap>a\.?\s?m\.?|p\.?\s?m\.?)(?![a-z])",
            text, re.I):
        hour = int(m.group("h")) % 12
        minute = int(m.group("m") or 0)
        if m.group("ap").lower().startswith("p"):
            hour += 12
        out.append({"hour": hour, "minute": minute, "start": m.start(),
                    "end": m.end(), "surface": m.group(0)})
    for m in re.finditer(r"\b(?P<h>\d{1,2}):(?P<m>\d{2})\b", text):
        hour, minute = int(m.group("h")), int(m.group("m"))
        if hour <= 23 and minute <= 59 and not any(
                x["start"] <= m.start() < x["end"] for x in out):
            out.append({"hour": hour, "minute": minute, "start": m.start(),
                        "end": m.end(), "surface": m.group(0)})
    return out


def _date_output_format(field: str, decl: Any) -> str:
    text = _decl_text(field, decl)
    typ = _type_of(decl)
    if "epoch" in text or "unix" in text:
        return "epoch"
    if re.search(r"\b\d{1,2}:\d{2}\b", text) and not re.search(
            r"year|month|day|date", text):
        return "time"
    if re.search(r"yyyy[-/]mm[-/]dd", text):
        return "ymd" if "/" not in re.search(
            r"yyyy[-/]mm[-/]dd", text).group(0) else "ymd_slash"
    if re.search(r"mm[/-]dd[/-]yyyy", text):
        return "mdy_slash"
    if re.search(r"dd[/-]mm[/-]yyyy", text):
        return "dmy_slash"
    if "datetime" in text or "timestamp" in text or typ == "integer":
        return "datetime"
    return "ymd"


def _render_date(mention: dict, fmt: str) -> Any:
    year = mention["year"]
    month = mention["month"]
    day = mention["day"]
    if fmt == "epoch":
        if year is None or day is None:
            return None
        import datetime as _dt
        return int(_dt.datetime(year, month, day, tzinfo=_dt.timezone.utc).timestamp())
    if fmt == "time":
        return None
    if day is None:
        if fmt == "ymd":
            return "%04d-%02d" % (year, month) if year else "%02d" % month
        return None
    if fmt == "ymd":
        return "%04d-%02d-%02d" % (year, month, day) if year else \
            "%02d-%02d" % (month, day)
    if fmt == "ymd_slash":
        return "%04d/%02d/%02d" % (year, month, day) if year else \
            "%02d/%02d" % (month, day)
    if fmt == "mdy_slash":
        return "%02d/%02d/%04d" % (month, day, year) if year else \
            "%02d/%02d" % (month, day)
    if fmt == "dmy_slash":
        return "%02d/%02d/%04d" % (day, month, year) if year else \
            "%02d/%02d" % (day, month)
    if fmt == "datetime":
        return "%04d-%02d-%02dT00:00:00" % (year, month, day) if year else None
    return None


def _date_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    family = _family(decl)
    temporal = _looks_temporal(field, decl)
    dates = _date_mentions(text)
    dates = dates + _relative_dates(text, dates)
    times = _time_mentions(text)
    if not dates and not times:
        return []
    if not temporal and family not in ("string", "any", "other", "integer"):
        return []
    fmt = _date_output_format(field, decl)
    out: list[Candidate] = []
    for mention in dates:
        rendered = _render_date(mention, fmt)
        if rendered is None and mention["year"] is not None:
            rendered = _render_date({**mention, "year": mention["year"]},
                                    "ymd" if family != "integer" else "epoch")
        if rendered is None:
            continue
        # a date field written as an integer wants the epoch form
        if family == "integer" and not isinstance(rendered, int):
            continue
        out.append(Candidate(
            value=rendered,
            mode="date",
            span=(mention["start"], mention["end"]),
            surface=mention["surface"],
            score=1.0 + (0.2 if mention["year"] is not None else 0.0),
            meta={"has_year": mention["year"] is not None,
                  "day": mention["day"] is not None}))
        # a datetime is also a valid whole-day date
        if fmt == "datetime" and family != "integer":
            out.append(Candidate(
                value="%04d-%02d-%02d" % (mention["year"], mention["month"],
                                          mention["day"])
                if mention["year"] and mention["day"] else None,
                mode="date", span=(mention["start"], mention["end"]),
                surface=mention["surface"], score=0.9,
                meta={"has_year": bool(mention["year"]), "day": True}))
    for mention in times:
        if family == "integer":
            # an hour argument ("at 11 PM") is the hour, 23
            out.append(Candidate(value=mention["hour"], mode="time",
                                 span=(mention["start"], mention["end"]),
                                 surface=mention["surface"], score=1.0,
                                 meta={"hour": mention["hour"]}))
        else:
            out.append(Candidate(
                value="%02d:%02d" % (mention["hour"], mention["minute"]),
                mode="time", span=(mention["start"], mention["end"]),
                surface=mention["surface"], score=1.0, meta={}))
    return [c for c in out if c.value is not None]


def _relative_dates(text: str, dates: list[dict]) -> list[dict]:
    """'ten days after July 10, 2029' -> 2029-07-20 (a derived date)."""
    import datetime as _dt
    out: list[dict] = []
    for m in re.finditer(
            r"(?P<n>[^,;.]{1,30}?)\s+(?P<unit>days?|weeks?|months?|years?)\s+"
            r"(?P<dir>after|before|later than|earlier than)\s+", text, re.I):
        amount = _first_number(m.group("n"))
        if amount is None:
            continue
        base = next((d for d in dates if d["start"] >= m.end()
                     and d["year"] and d["day"]), None)
        if base is None:
            continue
        try:
            day = _dt.date(base["year"], base["month"], base["day"])
        except ValueError:
            continue
        unit = m.group("unit").lower().rstrip("s")
        sign = -1 if m.group("dir").lower() in ("before", "earlier than") else 1
        n = int(round(amount)) * sign
        if unit == "day":
            day += _dt.timedelta(days=n)
        elif unit == "week":
            day += _dt.timedelta(weeks=n)
        elif unit == "month":
            month = day.month - 1 + n
            year = day.year + month // 12
            month = month % 12 + 1
            import calendar
            day = _dt.date(year, month, min(day.day,
                                           calendar.monthrange(year, month)[1]))
        else:
            day = day.replace(year=day.year + n)
        out.append({"year": day.year, "month": day.month, "day": day.day,
                    "start": m.start(), "end": base["end"],
                    "surface": text[m.start():base["end"]]})
    return out


# ---------------------------------------------------------------------------
# booleans
# ---------------------------------------------------------------------------

_TRUE_WORDS = {"yes", "true", "enable", "enabled", "include", "included",
               "with", "on", "allow", "allowed", "require", "required",
               "must", "always", "confirm", "confirmed", "accept",
               "activate", "active", "use", "keep", "should"}
_FALSE_WORDS = {"no", "false", "disable", "disabled", "exclude",
                "excluded", "without", "off", "deny", "denied", "never",
                "reject", "rejected", "deactivate", "inactive", "skip",
                "omit", "ignore", "shouldn't", "cannot", "can't", "don't",
                "doesn't", "isn't", "aren't", "won't", "not"}
_NEGATORS = {"not", "never", "no", "without", "don't", "doesn't", "isn't",
             "aren't", "won't", "cannot", "can't", "shouldn't", "n't"}


_NEGATIVE_PHRASES = (
    r"\bleave\s+(?:it\s+)?out\b", r"\bskip\b", r"\bomit\b", r"\bexclude\b",
    r"\bwithout\b", r"\bno\s+need\s+to\b", r"\bdo\s+not\b", r"\bdon'?t\b",
    r"\bnever\b", r"\bnot\s+(?:required|needed|include|allowed)\b",
    r"\bif\s+false\b", r"\bfor\s+false\b", r"\bavoid\b", r"\bdisable\b",
    r"\bturn\s+off\b", r"\bswitch\s+off\b",
)
_POSITIVE_PHRASES = (
    r"\bdo\s+(?:show|include|use|enable|return|print|keep)\b",
    r"\bgo\s+ahead\s+and\s+(?:show|include|use|enable|return|print|keep)\b",
    r"\bplease\s+(?:show|include|use|enable|return|print|keep)\b",
    r"\bif\s+true\b", r"\bfor\s+true\b", r"\benable\b", r"\bturn\s+on\b",
    r"\bswitch\s+on\b", r"\bmake\s+sure\b", r"\bensure\b",
)


def _bool_mentions(text: str) -> list[Candidate]:
    tokens = list(re.finditer(r"[A-Za-z']+", text))
    out: list[Candidate] = []
    for i, token in enumerate(tokens):
        word = token.group(0).lower()
        polarity = True if word in _TRUE_WORDS else (
            False if word in _FALSE_WORDS else None)
        if polarity is None:
            continue
        # negation scope: "do not include", "not required", "never allow"
        window = [t.group(0).lower() for t in tokens[max(0, i - 5):i]]
        negated = any(w in _NEGATORS for w in window)
        if negated:
            polarity = not polarity
        span = (token.start(), token.end())
        if negated and i:
            span = (tokens[max(0, i - 5)].start(), token.end())
        strength = 1.0 if word in {"yes", "no", "true", "false", "with",
                                  "without", "enabled", "disabled"} else 0.8
        out.append(Candidate(value=polarity, mode="boolean", span=span,
                             surface=text[span[0]:span[1]], score=strength,
                             meta={"word": word, "negated": negated}))
    for pattern, value in (
            [(p, False) for p in _NEGATIVE_PHRASES]
            + [(p, True) for p in _POSITIVE_PHRASES]):
        for m in re.finditer(pattern, text, re.I):
            out.append(Candidate(value=value, mode="boolean",
                                 span=(m.start(), m.end()),
                                 surface=m.group(0), score=1.0,
                                 meta={"phrase": m.group(0).lower()}))
    return out


def _field_bool_candidates(text: str, field: str) -> list[Candidate]:
    """A boolean argument named in the request is true unless it is negated."""
    out: list[Candidate] = []
    for word in _field_words(field):
        if len(word) < 4:
            continue
        for m in re.finditer(r"\b%s\w*" % re.escape(word), text, re.I):
            window = text[max(0, m.start() - 45):m.end() + 45]
            negated = any(re.search(p, window, re.I)
                          for p in _NEGATIVE_PHRASES)
            out.append(Candidate(
                value=not negated, mode="boolean",
                span=(m.start(), m.end()), surface=m.group(0),
                score=0.65, meta={"field_word": word, "negated": negated}))
    return out


# ---------------------------------------------------------------------------
# enums
# ---------------------------------------------------------------------------

def _enum_mentions(text: str, choices: Sequence[Any],
                   cues: dict[str, set[str]] | None = None) -> list[Candidate]:
    low = text.lower()
    out: list[Candidate] = []
    for choice in choices:
        surface = str(choice)
        word = surface.lower().strip()
        if not word:
            continue
        best: tuple[float, tuple[int, int], str] = (0.0, (0, 0), "")
        exact = re.search(r"\b%s\b" % re.escape(word), low)
        if exact:
            # a longer choice that matches is more specific: "Electropop"
            # beats the "Pop" inside it.
            best = (1.0 + len(word) / 1000.0,
                    (exact.start(), exact.end()), text[exact.start():exact.end()])
            exact_hit = True
        else:
            exact_hit = False
            # any inflection: "running" for "run"
            stem = word.rstrip("s") if word.endswith("s") else word
            m = re.search(r"\b%s\w*" % re.escape(stem), low) if len(stem) > 2 \
                else None
            if m:
                best = (0.75, (m.start(), m.end()), text[m.start():m.end()])
            else:
                tokens = set(_words(word))
                for m in re.finditer(r"[^.;!?]{1,80}", text):
                    window = set(_words(m.group(0)))
                    if tokens and tokens <= window:
                        score = 0.55 + 0.05 * len(tokens)
                        if score > best[0]:
                            best = (score, (m.start(), m.end()),
                                    m.group(0).strip())
                        break
                if not best[0]:
                    ratio = difflib.SequenceMatcher(None, word, low).ratio()
                    if ratio >= 0.72:
                        best = (0.5 * ratio, (0, len(text)), text)
        cue = (cues or {}).get(word) or set()
        cue = set(cue) | _ENUM_HINTS.get(word, set())
        if cue and cue & set(_words(text)):
            best = (best[0] + 0.25, best[1], best[2] or word)
        if best[0] > 0:
            out.append(Candidate(value=choice, mode="enum", span=best[1],
                                 surface=best[2], score=best[0],
                                 meta={"choice": surface, "exact": exact_hit}))
    out.sort(key=lambda c: -c.score)
    return out


# ---------------------------------------------------------------------------
# lists and objects
# ---------------------------------------------------------------------------

def _coerce_item(raw: Any, decl: Any) -> Any:
    """One list item / object member as its declared type."""
    family = _family(decl)
    text = str(raw).strip().strip("'\"").strip()
    if not text:
        return None
    if family == "string":
        return text
    num = number_value(text)
    if family in ("number", "integer"):
        if num is None:
            nums = _number_mentions(text)
            num = nums[0]["value"] if nums else None
        if num is None:
            return None
        if family == "integer":
            return int(round(num))
        return float(num) if _type_of(decl) in ("float", "double", "decimal") \
            else num
    if family == "boolean":
        mentions = _bool_mentions(text)
        if mentions:
            return mentions[0].value
        low = text.lower()
        if low in ("true", "yes", "on"):
            return True
        if low in ("false", "no", "off"):
            return False
        return None
    if family == "array":
        return _list_from_text(text, decl)
    if family == "object":
        parsed = _parse_literal(text)
        return parsed if isinstance(parsed, dict) else None
    return text


def _parse_literal(text: Any) -> Any:
    if not isinstance(text, str):
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        import ast
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def _anchor_positions(text: str, words: Sequence[str]) -> list[int]:
    out: list[int] = []
    for word in words:
        for m in re.finditer(r"\b%s\b" % re.escape(word), text, re.I):
            out.append(m.start())
    return sorted(set(out))


def _anchored_segment(text: str, anchors: Sequence[int], limit: int = 180) -> str:
    if not anchors:
        return ""
    start = anchors[0]
    end = min(len(text), start + limit)
    for pos in anchors[1:]:
        if pos > start + 4:
            end = min(end, pos)
            break
    segment = text[start:end]
    # a list or a value never crosses a clause boundary
    cut = re.search(r"[;?]|\.\s", segment)
    if cut:
        segment = segment[:cut.start()]
    return segment


def _split_items(raw: str) -> list[str]:
    raw = re.split(r"\b(?:and|or)\b", raw)[-1] if False else raw
    parts = re.split(r"\s*(?:,|;|\band\b|\bor\b|&)\s*", raw)
    return [p.strip(" .;:") for p in parts if p.strip(" .;:")]


def _list_from_text(text: str, decl: Any) -> list | None:
    items_decl = _items_of(decl)
    parts = _split_items(text)
    out = []
    for part in parts:
        value = _coerce_item(part, items_decl)
        if value is not None:
            out.append(value)
    if not out:
        return None
    if _family(items_decl) == "array" and not isinstance(out[0], list):
        return [out]
    return out


def _list_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    out: list[Candidate] = []
    for _kind, parsed, start, end, _score in literal_spans(text):
        if isinstance(parsed, list):
            out.append(Candidate(value=parsed, mode="list",
                                 span=(start, end), surface=text[start:end],
                                 score=1.2, meta={"source": "literal"}))
    anchors = _anchor_positions(text, _field_words(field))
    segments = [(a, _anchored_segment(text, [a])) for a in anchors]
    for anchor, segment in segments:
        if not segment:
            continue
        body = re.sub(r"^[\w ]{0,30}?\s*(?:is|are|:|=)\s*", "", segment,
                      flags=re.I)
        value = _list_from_text(body, decl)
        if value and len(value) >= 2:
            out.append(Candidate(value=value, mode="list",
                                 span=(anchor, anchor + len(segment)),
                                 surface=segment[:120], score=1.0,
                                 meta={"source": "anchored"}))
        quoted = re.findall(r"['\"]([^'\"]{1,40})['\"]", segment)
        if len(quoted) >= 2:
            coerced = [_coerce_item(q, _items_of(decl)) for q in quoted]
            coerced = [c for c in coerced if c is not None]
            if len(coerced) >= 2:
                out.append(Candidate(value=coerced, mode="list",
                                     span=(anchor, anchor + len(segment)),
                                     surface=segment[:120], score=0.95,
                                     meta={"source": "quoted"}))
    return out


def _object_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    out: list[Candidate] = []
    for _kind, parsed, start, end, _score in literal_spans(text):
        if isinstance(parsed, dict):
            out.append(Candidate(value=parsed, mode="object",
                                 span=(start, end), surface=text[start:end],
                                 score=1.2, meta={"source": "literal"}))
    props = _props_of(decl)
    if props:
        built: dict[str, Any] = {}
        span_start = span_end = None
        for name, prop_decl in props.items():
            word = str(name).replace("_", " ")
            m = re.search(
                r"\b%s\b\W{0,6}(?:is|:|=|of)?\W{0,4}"
                r"(?P<v>.{1,80}?)"
                r"(?=\s*(?:[,;.]|$|\band\b\s+\w[\w ]{0,20}\s+"
                r"(?:is|:|=)))" % re.escape(word), text, re.I)
            if not m:
                continue
            raw = m.group("v").strip().strip("'\"")
            value = _coerce_item(raw, prop_decl)
            if _family(prop_decl) in ("number", "integer") \
                    and not isinstance(value, (int, float)):
                expr = _arithmetic_mentions(raw)
                if expr:
                    value = expr[0].value
            elif _enum_values(prop_decl):
                choices = _enum_mentions(raw, _enum_values(prop_decl))
                if choices:
                    value = choices[0].value
            if value is None and _family(prop_decl) == "string":
                value = raw
            if value is None:
                continue
            built[name] = value
            span_start = m.start() if span_start is None else span_start
            span_end = m.end()
        if built and (len(built) == len(props)
                      or set(built) >= set(_required_of(decl))):
            out.append(Candidate(value=built, mode="object",
                                 span=(span_start, span_end),
                                 surface=text[span_start:span_end], score=0.9,
                                 meta={"source": "anchored"}))
    return out


# ---------------------------------------------------------------------------
# generic strings, defaults and the candidate set
# ---------------------------------------------------------------------------

def _string_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    out: list[Candidate] = []
    words = _field_words(field)
    anchors = _anchor_positions(text, words)
    anchor_re = r"(?:%s)" % "|".join(re.escape(w) for w in words) if words \
        else None
    segment = _anchored_segment(text, anchors)
    if segment:
        # "name: Ada" / "the name is Ada"
        m = re.search(r"(?:is|:|=|called|named)\s+"
                      r"(['\"]?)([^,;.\n]{1,80})\1", segment, re.I)
        if m:
            value = m.group(2).strip()
            if value and not re.fullmatch(r"(?:the|a|an|and|or)", value,
                                         re.I):
                out.append(Candidate(value=value, mode="copy",
                                     span=(anchors[0] + m.start(2),
                                           anchors[0] + m.end(2)),
                                     surface=value, score=0.8,
                                     meta={"source": "anchored"}))
        for q in re.finditer(r"['\"]([^'\"]{1,80})['\"]", segment):
            out.append(Candidate(value=q.group(1), mode="copy",
                                 span=(anchors[0] + q.start(1),
                                       anchors[0] + q.end(1)),
                                 surface=q.group(1), score=0.85,
                                 meta={"source": "quoted"}))
    if anchor_re:
        # "use X for the field", "X is the field", "field: X"
        patterns = (
            (r"\b(?:use|set)\s+(?P<v>[^,;.\n]{1,60}?)\s+(?:for|as)\s+"
             r"(?:the\s+)?%s\b" % anchor_re, 0.9),
            (r"\b(?P<v>[^,;.\n]{1,60}?)\s+(?:is|for)\s+(?:the\s+)?%s\b"
             % anchor_re, 0.75),
            (r"\b%s\b\s*(?:is|:|=)\s*(?P<v>[^,;.\n]{1,60})" % anchor_re, 0.8),
        )
        for pattern, score in patterns:
            for m in re.finditer(pattern, text, re.I):
                value = m.group("v").strip().strip("'\"")
                value = re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.I)
                if not value or len(value) > 60:
                    continue
                out.append(Candidate(value=value, mode="copy",
                                     span=(m.start("v"), m.end("v")),
                                     surface=value, score=score,
                                     meta={"source": "label"}))
    for kind, value, start, end, score in month_spans(text):
        if re.search(r"\bmonth\b", _decl_text(field, decl)):
            out.append(Candidate(value=value, mode="month",
                                 span=(start, end), surface=value,
                                 score=score, meta={}))
    return out


def _format_candidates(text: str, field: str, decl: Any) -> list[Candidate]:
    """The output shape a request names: "in the form of dictionary"."""
    out: list[Candidate] = []
    for m in re.finditer(
            r"\b(?:in the form of|return(?:ed)? as|output as|format(?:ted)? as"
            r"|as an?)\s+([A-Za-z][\w -]{1,30})", text, re.I):
        value = m.group(1).strip().lower()
        out.append(Candidate(value=value, mode="format",
                             span=(m.start(1), m.end(1)), surface=value,
                             score=0.7, meta={}))
    return out


def _default_candidate(field: str, decl: Any) -> list[Candidate]:
    if not isinstance(decl, dict) or "default" not in decl:
        return []
    value = decl.get("default")
    if value is None:
        return []
    return [Candidate(value=value, mode="default", span=None, surface="",
                      score=0.6, meta={"declared": True})]


def generate_candidates(query: str, field: str, decl: Any) -> list[Candidate]:
    """Every typed candidate for one argument, best first by heuristic.

    The order is only a prior: ``ValueGate`` re-scores the set.  Duplicates
    (same JSON value) keep the highest-scoring mode.
    """
    text = str(query or "")
    decl = decl if isinstance(decl, dict) else {}
    family = _family(decl)
    out: list[Candidate] = []
    enum = _enum_values(decl)
    if enum:
        out.extend(_enum_mentions(text, enum, _enum_cues(decl)))
        out.extend(_ordinal_enum_candidates(text, enum))
    else:
        described = _description_enum(decl)
        if described:
            out.extend(_enum_mentions(text, described, _enum_cues(decl)))
            out.extend(_ordinal_enum_candidates(text, described))
    if family == "boolean":
        out.extend(_bool_mentions(text))
        out.extend(_field_bool_candidates(text, field))
    elif family in ("number", "integer"):
        out.extend(_number_candidates(text, field, decl))
        out.extend(_arithmetic_mentions(text))
    elif family == "array":
        out.extend(_list_candidates(text, field, decl))
        out.extend(_range_candidates(text, field, decl))
    elif family == "object":
        out.extend(_object_candidates(text, field, decl))
    else:
        out.extend(_date_candidates(text, field, decl))
        out.extend(_number_candidates(text, field, decl))
        out.extend(_arithmetic_mentions(text))
        out.extend(_bool_mentions(text))
        out.extend(_string_candidates(text, field, decl))
        out.extend(_format_candidates(text, field, decl))
        if family == "string":
            out.extend(_list_candidates(text, field, decl))
            out.extend(_object_candidates(text, field, decl))
            out.extend(_range_candidates(text, field, decl))
    out.extend(_default_candidate(field, decl))

    merged: dict[str, Candidate] = {}
    for cand in out:
        if cand.value is None:
            continue
        if not _valid_value(cand.value, decl) and cand.mode not in (
                "default", "format"):
            continue
        key = cand.key()
        if key not in merged or cand.score > merged[key].score:
            merged[key] = cand
    ranked = sorted(merged.values(), key=lambda c: -c.score)
    return ranked


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------

#: Feature order is part of the stored weight contract.
FEATURES = (
    "bias",
    "mode_date", "mode_time", "mode_number", "mode_percent", "mode_currency",
    "mode_unit_convert", "mode_boolean", "mode_enum", "mode_list",
    "mode_object", "mode_default", "mode_copy", "mode_format", "mode_month",
    "mode_arithmetic", "mode_range",
    # schema agreement
    "type_match", "valid", "enum_member", "item_type_match",
    # grounding
    "grounded", "span_len", "anchor_dist", "has_year", "has_day",
    "has_unit", "has_currency", "has_percent", "word_numeral",
    # ambiguity / agreement
    "n_same_mode", "n_candidates", "margin", "heuristic",
    # field and description evidence
    "field_in_query", "desc_cue", "fraction_wanted", "fraction_cand",
    "temporal_field", "money_field", "required",
    # default-specific
    "declared_default", "query_silent", "default_x_silent",
    # list/object shape
    "list_len", "nested_ok",
    # comparison with the value already bound
    "is_current", "current_exists", "current_grounded", "current_valid",
    "same_as_current",
)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _feature_dict(cand: Candidate, ctx: dict) -> dict[str, float]:
    query: str = ctx["query"]
    field: str = ctx["field"]
    decl: dict = ctx["decl"]
    family = _family(decl)
    value = cand.value
    text = query.lower()
    surface = str(cand.surface or "")
    span = cand.span

    def has(name: str) -> float:
        return 1.0 if name in cand.mode else 0.0

    f: dict[str, float] = {name: 0.0 for name in FEATURES}
    f["bias"] = 1.0
    for mode in ("date", "time", "number", "percent", "currency",
                 "unit_convert", "boolean", "enum", "list", "object",
                 "default", "copy", "format", "month", "arithmetic", "range"):
        f["mode_" + mode] = has(mode)
    f["type_match"] = 1.0 if _valid_value(value, decl) else 0.0
    f["valid"] = f["type_match"]
    enum = _enum_values(decl)
    f["enum_member"] = 1.0 if enum and any(
        _value_key(value) == _value_key(e) for e in enum) else 0.0
    items = _items_of(decl)
    if family == "array" and isinstance(value, list) and items:
        f["item_type_match"] = sum(
            1.0 for v in value if _valid_value(v, items)) / max(1, len(value))
    f["grounded"] = 1.0 if surface and surface.lower() in text else (
        1.0 if isinstance(value, str) and value.lower() in text else 0.0)
    f["span_len"] = (
        math.log1p(abs(span[1] - span[0])) / 5.0 if span else 0.0)
    anchors = _anchor_positions(query, _field_words(field))
    if span and anchors:
        dist = min(abs(span[0] - a) for a in anchors)
        f["anchor_dist"] = max(0.0, 1.0 - dist / 120.0)
    elif not anchors:
        f["anchor_dist"] = 0.3
    f["has_year"] = 1.0 if cand.meta.get("has_year") else 0.0
    f["has_day"] = 1.0 if cand.meta.get("day") else 0.0
    f["has_unit"] = 1.0 if cand.meta.get("unit") else 0.0
    f["has_currency"] = 1.0 if cand.meta.get("currency") else 0.0
    f["has_percent"] = 1.0 if cand.mode == "percent" else 0.0
    f["word_numeral"] = 1.0 if cand.meta.get("kind") == "word" else 0.0
    same = [c for c in ctx["candidates"] if c.mode == cand.mode]
    f["n_same_mode"] = math.log1p(len(same)) / 3.0
    f["n_candidates"] = math.log1p(len(ctx["candidates"])) / 4.0
    scores = sorted((c.score for c in ctx["candidates"]), reverse=True)
    top = scores[0] if scores else 0.0
    second = scores[1] if len(scores) > 1 else 0.0
    f["margin"] = max(0.0, (cand.score - second) / (top or 1.0))
    f["heuristic"] = min(1.0, cand.score / 1.5)
    f["field_in_query"] = 1.0 if anchors else 0.0
    desc_words = {w for w in _words(_decl_text(field, decl)) if len(w) > 3}
    f["desc_cue"] = _jaccard(desc_words, set(_words(surface)))
    f["fraction_wanted"] = 1.0 if wants_fraction(field, decl) else 0.0
    f["fraction_cand"] = 1.0 if cand.meta.get("fraction") else 0.0
    f["temporal_field"] = 1.0 if _looks_temporal(field, decl) else 0.0
    f["money_field"] = 1.0 if _looks_money(field, decl) else 0.0
    f["required"] = 1.0 if ctx.get("required") else 0.0
    f["declared_default"] = 1.0 if cand.mode == "default" else 0.0
    grounded_alt = any(
        other.mode != "default" and (
            other.span is not None
            or (other.surface and other.surface.lower() in text))
        for other in ctx["candidates"])
    f["query_silent"] = 0.0 if grounded_alt else 1.0
    f["default_x_silent"] = f["declared_default"] * f["query_silent"]
    f["list_len"] = (
        min(len(value), 8) / 8.0 if isinstance(value, list) else 0.0)
    f["nested_ok"] = 1.0 if isinstance(value, (list, dict)) and \
        _valid_value(value, decl) else 0.0
    current = ctx.get("current")
    f["is_current"] = 1.0 if cand.mode == "current" else 0.0
    f["current_exists"] = 1.0 if current is not None else 0.0
    f["current_grounded"] = 1.0 if current is not None and str(
        current).lower() in text else 0.0
    f["current_valid"] = 1.0 if current is not None and _valid_value(
        current, decl) else 0.0
    f["same_as_current"] = 1.0 if current is not None and \
        _value_key(cand.value) == _value_key(current) else 0.0
    return f


def _sigmoid(x: float) -> float:
    if x < -60:
        return 0.0
    if x > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


class ValueGate:
    """Logistic gate over :data:`FEATURES` with a conservative prior.

    The built-in weights are the prior: a valid, grounded candidate whose
    type matches the schema is trusted; a default alone is not.  Learned
    weights replace them wholesale when loaded, so the prior never leaks
    into a measured model.
    """

    def __init__(self, weights: dict[str, float] | None = None,
                 add_threshold: float = 0.5,
                 replace_threshold: float = 0.65,
                 margin: float = 0.1,
                 add_policy: str = "required",
                 weak_only: bool = True,
                 add_modes: Sequence[str] | None = None,
                 repair_invalid: bool = True,
                 required_add_threshold: float = 0.5,
                 repair_rules: Sequence[str] | None = None) -> None:
        self.weights = dict(weights or PRIOR_WEIGHTS)
        self.add_threshold = float(add_threshold)
        self.replace_threshold = float(replace_threshold)
        self.margin = float(margin)
        #: "required" adds only required arguments (and explicit defaults
        #: under "required+default"); "all" adds any gated candidate.
        self.add_policy = str(add_policy)
        #: Only repair an existing value the organ can point at a defect.
        self.weak_only = bool(weak_only)
        #: Modes an optional argument may be added from ("default" is the
        #: only one the hand policy trusts without a learned calibration).
        self.add_modes = list(add_modes or ("default",))
        #: An existing value that violates its own schema cannot be right:
        #: replace it with the best typed candidate even if it ranks below
        #: the current one (the row is already failing on the type check).
        self.repair_invalid = bool(repair_invalid)
        #: A required argument that is absent already fails the schema; a
        #: weaker candidate can still only help, so it gets a lower bar.
        self.required_add_threshold = float(required_add_threshold)
        #: Named high-precision repairs for an existing value.  Each rule is
        #: a visible defect plus a better-grounded candidate; the pair is
        #: what makes the replacement safe, not the gate score alone.
        self.repair_rules = list(repair_rules if repair_rules is not None
                                 else DEFAULT_REPAIR_RULES)

    def score(self, cand: Candidate, ctx: dict) -> float:
        feats = _feature_dict(cand, ctx)
        z = sum(self.weights.get(name, 0.0) * value
                for name, value in feats.items())
        cand.meta["features"] = feats
        return _sigmoid(z)

    def rank(self, candidates: list[Candidate], ctx: dict) -> list[Candidate]:
        for cand in candidates:
            cand.score = self.score(cand, ctx)
        return sorted(candidates, key=lambda c: -c.score)

    @classmethod
    def load(cls, path: str | os.PathLike) -> "ValueGate":
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        gate = cls(payload.get("weights"), **{
            k: payload[k] for k in ("add_threshold", "replace_threshold",
                                   "margin", "add_policy", "weak_only")
            if k in payload})
        if "add_modes" in payload:
            gate.add_modes = list(payload["add_modes"])
        if "repair_invalid" in payload:
            gate.repair_invalid = bool(payload["repair_invalid"])
        if "required_add_threshold" in payload:
            gate.required_add_threshold = float(
                payload["required_add_threshold"])
        if "repair_rules" in payload:
            gate.repair_rules = list(payload["repair_rules"])
        gate.meta = {k: v for k, v in payload.items() if k != "weights"}
        return gate

    def save(self, path: str | os.PathLike) -> None:
        payload = {"weights": self.weights,
                   "add_threshold": self.add_threshold,
                   "replace_threshold": self.replace_threshold,
                   "margin": self.margin,
                   "add_policy": self.add_policy,
                   "weak_only": self.weak_only,
                   "add_modes": list(self.add_modes),
                   "repair_invalid": self.repair_invalid,
                   "required_add_threshold": self.required_add_threshold,
                   "repair_rules": list(self.repair_rules),
                   "features": list(FEATURES)}
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True)


#: A conservative hand prior used when no learned weights are available.
PRIOR_WEIGHTS = {
    "bias": -1.6,
    "valid": 1.4,
    "grounded": 1.2,
    "anchor_dist": 0.9,
    "type_match": 0.6,
    "enum_member": 1.2,
    "has_year": 0.7,
    "has_day": 0.5,
    "temporal_field": 0.5,
    "money_field": 0.4,
    "fraction_wanted": 0.6,
    "fraction_cand": 0.8,
    "mode_date": 0.4,
    "mode_number": 0.4,
    "mode_percent": 0.2,
    "mode_boolean": 0.5,
    "mode_enum": 0.8,
    "mode_default": -0.4,
    "declared_default": -0.4,
    "mode_list": 0.3,
    "mode_object": 0.2,
    "nested_ok": 0.4,
    "item_type_match": 0.8,
    "margin": 0.6,
}

#: The shipped learned weights, when the training run produced them.
WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "value_completion_weights.json")

#: The repair rules the shipped gate applies to an existing value.  Every
#: rule pairs a visible defect in the current value with a better-grounded
#: candidate; none of them looks at the expected answer.
DEFAULT_REPAIR_RULES = (
    "toolname", "extends", "enum_mismatch", "percent", "invalid",
    "grounded_enum",
)


def _repair_hits(current: Any, best: Candidate, decl: Any, call_name: str,
                 query: str, candidates: Sequence[Candidate] = ()) -> set[str]:
    tags: set[str] = set()
    low = str(current).lower() if isinstance(current, str) else ""
    name = str(call_name or "").lower()
    if low and name and (low in name or name in low):
        # the binder copied the operation's own name into an argument
        tags.add("toolname")
    if low and isinstance(best.value, str) \
            and best.value.lower().startswith(low) \
            and len(best.value) > len(current):
        tags.add("extends")
    enum = _enum_values(decl)
    if enum and best.mode == "enum" and not any(
            _value_key(current) == _value_key(e) for e in enum):
        tags.add("enum_mismatch")
    if best.mode == "percent":
        tags.add("percent")
    if not _valid_value(current, decl) and _valid_value(best.value, decl):
        tags.add("invalid")
    exact_enum = [c for c in candidates
                  if c.mode == "enum" and c.meta.get("exact")]
    if best.mode == "enum" and best.meta.get("exact") \
            and len(exact_enum) == 1:
        tags.add("grounded_enum")
    return tags


def gate_from_env() -> ValueGate:
    """The learned gate when present, else the built-in prior."""
    path = os.environ.get("REBAR_VALUE_COMPLETION_WEIGHTS") or WEIGHTS_PATH
    if path and os.path.isfile(path):
        return ValueGate.load(path)
    return ValueGate()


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
