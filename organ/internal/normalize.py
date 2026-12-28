"""Turn a raw string into a value that matches a tool-argument schema, or say why it cannot.

Only the schema keys "type", "enum", "items" and "description" are read. Anything else
is ignored, because the graph schema module does not support it. The result is always a
typed Normalized: "done" with a value, "ambiguous" with candidates, or "failed" with a
reason code. Nothing is guessed.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from decimal import Decimal
from itertools import product
from typing import Any

STATUSES = ("done", "ambiguous", "failed")
_TYPES = ("string", "integer", "number", "boolean", "array")
_BOOLEANS = {"yes": True, "true": True, "on": True, "no": False, "false": False, "off": False}
_NUMERIC = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_DATE_HINT = re.compile(r"\bdates?\b", re.IGNORECASE)
# Numeric date with one separator used consistently. The separator must repeat (\2).
_NUMERIC_DATE = re.compile(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{4})")
_WORD_VALUES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_ONE_TO_NINE = "(?:one|two|three|four|five|six|seven|eight|nine)"
_TEEN = "(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
_TENS = "(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_SEP = r"[\s-]+"
_BELOW_100 = f"(?:{_TEEN}|{_TENS}(?:{_SEP}{_ONE_TO_NINE})?|{_ONE_TO_NINE})"
_BELOW_1000 = (f"(?:{_ONE_TO_NINE}{_SEP}hundred(?:{_SEP}and)?(?:{_SEP}{_BELOW_100})?"
               f"|{_BELOW_100})")
_WORDS = re.compile(
    rf"(?:(?P<m>{_BELOW_1000}){_SEP}million)?"
    rf"(?:(?:{_SEP})?(?P<k>{_BELOW_1000}){_SEP}thousand)?"
    rf"(?:(?:{_SEP})?(?P<r>{_BELOW_1000}))?")


@dataclass(frozen=True)
class Normalized:
    """Outcome of normalize(). `value` is set only when status is "done"."""

    status: str
    value: Any = None
    candidates: tuple = ()
    reason: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")


def _done(raw: str, value: Any) -> Normalized:
    return Normalized("done", value, (), "", raw)


def _failed(raw: str, reason: str) -> Normalized:
    return Normalized("failed", None, (), reason, raw)


def normalize(raw: str, schema: dict) -> Normalized:
    """Coerce `raw` to the type described by `schema`. Never raises for bad input."""
    if not isinstance(raw, str):
        return _failed("", "not_text")
    if not isinstance(schema, dict):
        return _failed(raw, "invalid_schema")
    kind = schema.get("type", "string")
    if kind not in _TYPES:
        return _failed(raw, "unsupported_type")
    enum = schema.get("enum")
    if enum is not None and not isinstance(enum, list):
        return _failed(raw, "invalid_schema")
    if kind == "array":
        return _array(raw, schema, enum)
    if kind == "string":
        return _string(raw, schema, enum)
    return _scalar(raw, kind, enum)


# ---- strings ----

def _loose(text: str) -> str:
    """Key for enum matching: case, whitespace, underscore and hyphen are ignored."""
    return re.sub(r"[\s_-]+", "", text).casefold()


def _pick_loose(raw: str, enum: list[Any]) -> Normalized:
    key = _loose(raw)
    hits: list[str] = []
    for member in enum:
        if isinstance(member, str) and _loose(member) == key and member not in hits:
            hits.append(member)
    if not hits:
        return _failed(raw, "not_in_enum")
    if len(hits) == 1:
        return _done(raw, hits[0])
    return Normalized("ambiguous", None, tuple(hits), "ambiguous_enum", raw)


def _numeric_date(raw: str) -> Normalized | None:
    """Resolve day/month order for a numeric date. None when the text is not such a date."""
    match = _NUMERIC_DATE.fullmatch(raw.strip())
    if match is None:
        return None
    first, second, year = int(match.group(1)), int(match.group(3)), int(match.group(4))
    options: list[str] = []
    for month, day in ((first, second), (second, first)):
        try:
            iso = datetime.date(year, month, day).isoformat()
        except ValueError:
            continue
        if iso not in options:
            options.append(iso)
    if not options:
        return _failed(raw, "invalid_date")
    if len(options) == 1:
        return _done(raw, options[0])
    return Normalized("ambiguous", None, tuple(options), "ambiguous_date", raw)


def _string(raw: str, schema: dict, enum: list[Any] | None) -> Normalized:
    if enum is not None:
        return _pick_loose(raw, enum)
    description = schema.get("description")
    if isinstance(description, str) and _DATE_HINT.search(description):
        dated = _numeric_date(raw)
        if dated is not None:
            return dated
    return _done(raw, raw)


# ---- integers, numbers, booleans ----

def _words_value(text: str) -> int | None:
    """Value of an English number phrase such as 'one hundred and five', or None."""
    phrase = " ".join(text.casefold().split())
    sign = 1
    if phrase.startswith("negative "):
        sign = -1
        phrase = phrase[len("negative "):]
    if phrase == "zero":
        return 0
    match = _WORDS.fullmatch(phrase)
    if match is None or not any(match.group(g) for g in ("m", "k", "r")):
        return None
    total = 0
    if match.group("m"):
        total += _group_value(match.group("m")) * 1_000_000
    if match.group("k"):
        total += _group_value(match.group("k")) * 1_000
    if match.group("r"):
        total += _group_value(match.group("r"))
    return sign * total


def _group_value(group: str) -> int:
    """Value of a below-1000 phrase that _WORDS has already validated."""
    total = 0
    for token in re.split(r"[\s-]+", group):
        if token == "hundred":
            total *= 100
        elif token != "and":
            total += _WORD_VALUES[token]
    return total


def _parse_number(text: str, integer_only: bool) -> int | float | str:
    """Return the number, or a reason code string when it cannot be one."""
    if _NUMERIC.fullmatch(text):
        dec = Decimal(text.replace(",", ""))
        has_point = "." in text
    else:
        words = _words_value(text)
        if words is None:
            return "not_a_number"
        dec = Decimal(words)
        has_point = False
    if integer_only:
        if dec != dec.to_integral_value():
            return "not_integral"
        return int(dec)
    if not has_point and dec == dec.to_integral_value():
        return int(dec)
    return float(dec)


def _exact_member(value: Any, enum: list[Any]) -> Any | None:
    for member in enum:
        if isinstance(member, bool) != isinstance(value, bool):
            continue
        if member == value:
            return member
    return None


def _scalar(raw: str, kind: str, enum: list[Any] | None) -> Normalized:
    text = raw.strip()
    if kind == "boolean":
        if text.casefold() not in _BOOLEANS:
            return _failed(raw, "not_boolean")
        value: Any = _BOOLEANS[text.casefold()]
    else:
        parsed = _parse_number(text, integer_only=kind == "integer")
        if isinstance(parsed, str):
            return _failed(raw, parsed)
        value = parsed
    if enum is None:
        return _done(raw, value)
    member = _exact_member(value, enum)
    if member is None:
        return _failed(raw, "not_in_enum")
    return _done(raw, member)


# ---- arrays ----

def _is_word(char: str) -> bool:
    return char.isalnum() or char == "_"


_AND = re.compile(r"\s+and\s+", re.IGNORECASE)


def _split_items(raw: str) -> list[str] | None:
    """Split on commas and the word 'and' outside quotes. None when a quote never closes."""
    pieces: list[str] = []
    piece_start = 0
    quote: str | None = None
    i = 0
    while i < len(raw):
        char = raw[i]
        if quote is not None:
            following = raw[i + 1] if i + 1 < len(raw) else ""
            if char == quote and (quote != "'" or not _is_word(following)):
                quote = None
            i += 1
            continue
        if char in "\"`" or (char == "'" and (i == 0 or not _is_word(raw[i - 1]))):
            quote = char
        elif char == ",":
            pieces.append(raw[piece_start:i])
            piece_start = i + 1
        elif char.isspace():
            match = _AND.match(raw, i)
            if match is not None:
                pieces.append(raw[piece_start:i])
                piece_start = match.end()
                i = match.end()
                continue
        i += 1
    if quote is not None:
        return None
    pieces.append(raw[piece_start:])
    return [piece.strip() for piece in pieces if piece.strip()]


def _array(raw: str, schema: dict, enum: list[Any] | None) -> Normalized:
    items = schema.get("items", {})
    if not isinstance(items, dict):
        return _failed(raw, "invalid_schema")
    pieces = _split_items(raw)
    if pieces is None:
        return _failed(raw, "unbalanced_quote")
    results = [normalize(piece, items) for piece in pieces]
    for result in results:
        if result.status == "failed":
            return _failed(raw, result.reason)
    options = [
        result.candidates if result.status == "ambiguous" else (result.value,)
        for result in results
    ]
    combos: list[list[Any]] = []
    for combo in product(*options):
        if enum is not None and _exact_member(list(combo), enum) is None:
            continue
        if list(combo) not in combos:
            combos.append(list(combo))
    if not combos:
        return _failed(raw, "not_in_enum")
    if len(combos) == 1:
        return _done(raw, combos[0])
    return Normalized("ambiguous", None, tuple(combos), "ambiguous_item", raw)
