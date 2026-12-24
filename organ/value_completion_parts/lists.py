"""List and object candidates, and the item coercion they share."""
import json
import re
from typing import Any, List

from organ.call_binder import literal_spans, number_value
from organ.value_completion_parts.booleans import _bool_mentions
from organ.value_completion_parts.common import (Candidate, _anchor_positions,
                                                 _anchored_segment, _enum_values,
                                                 _family, _field_words,
                                                 _items_of, _props_of,
                                                 _required_of, _type_of)
from organ.value_completion_parts.enums import _enum_mentions
from organ.value_completion_parts.numbers import (_arithmetic_mentions,
                                                  _number_mentions)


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


def _split_items(raw: str) -> list[str]:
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
