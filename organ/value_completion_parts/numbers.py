"""Number candidates: digit/word numerals, units, arithmetic, ranges."""
import math
import re
from typing import Any, Sequence

from organ.call_binder import unit_family
from organ.value_completion_parts.common import (Candidate, _decl_text,
                                                 _family)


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
