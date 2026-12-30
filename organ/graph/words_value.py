"""Words as the value a parameter's schema asks for: numbers written or spelt, choices, lists."""
from __future__ import annotations

import re
from typing import Any

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_SEPARATOR = re.compile(r"\s*(?:,|;|\band\b|\by\b)\s*")
_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
          "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
          "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000}


def _spelt_number(text: str) -> int | None:
    """An English number written in words ("six", "twenty five", "two thousand"), or None.

    Only a span made of number words counts: "six months" is not a number, so it is refused.
    """
    words = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    if not words or any(w not in _UNITS and w not in _TENS and w not in _SCALES and w != "and"
                        for w in words):
        return None
    total, group = 0, 0
    for w in words:
        if w == "and":
            continue
        if w in _UNITS:
            group += _UNITS[w]
        elif w in _TENS:
            group += _TENS[w]
        elif w == "hundred":
            group = max(group, 1) * 100
        else:
            total += max(group, 1) * _SCALES[w]
            group = 0
    return total + group


def convert(words: str, spec: dict) -> tuple[bool, Any]:
    """(fits, value) of the request's words under a parameter's schema."""
    kind, enum = spec.get("type"), spec.get("enum")
    text = words.strip().strip("\"'`“”‘’").strip()
    if enum:
        match = [m for m in enum if str(m).lower() == text.lower()]
        match = match or [m for m in enum if str(m).lower() in text.lower() or text.lower() in str(m).lower()]
        return (True, match[0]) if len(match) == 1 else (False, None)
    if kind in ("integer", "number"):
        found = _NUMBER.search(text)
        if not found:
            spelt = _spelt_number(text)
            if spelt is None:
                return False, None
            value = float(spelt)
        else:
            value = float(found.group().replace(",", ""))
        if kind == "integer" and value != int(value):
            return False, None
        return True, int(value) if kind == "integer" else value
    if kind == "boolean":
        return True, not re.search(r"\b(?:no|not|false|without|never|disable[ds]?)\b", text, re.I)
    if kind == "array":
        items = [convert(part, spec.get("items") or {"type": "string"})
                 for part in _SEPARATOR.split(text.strip("[]() ")) if part]
        return bool(items) and all(ok for ok, _ in items), [value for _, value in items]
    if kind == "object":
        return False, None   # a span of words is not a structure
    return bool(text), text
