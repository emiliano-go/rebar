"""Schema-conditioned function planner: a non-autoregressive call organ.

Why this exists
---------------
``SchemaCallDecoder`` (the PointerCopyGenHead / PCG head) generates the whole
call as text: ``<call> @0(name=value, ...) </call>``.  Exact-match therefore
requires the head to learn call syntax, quoting/repr, tool indexing *and*
argument content in one small decoder.  Argument values that are not a literal
copy of the query span (numbers written as words, booleans, enum spellings,
dates, defaults, containers) have to come from the factorised vocabulary
branch, which is the measured bottleneck.

This organ factorises the decision into the three things the task actually
asks for, each with its own supervised objective:

1. method selection - one multi-label logit per offered tool, conditioned on
   the query and on that tool's schema tokens;
2. call multiplicity - an active logit per (tool, call-slot);
3. argument binding - per (tool, slot, parameter) a presence logit and a
   start/end pointer over the query tokens, followed by deterministic type
   coercion.

There is no call syntax to generate and no vocabulary bottleneck for values:
every argument value is either copied from the query or normalised by rules.
The encoder stays frozen; only this head is trained.

Only Savant/open schema pairs are training data.  BFCL evaluation files are
never read here.
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re
import string
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

QUERY_PREFIX = "[TASK: CALL] User: "
TOOL_MARK = "[TOOL @%d] "

#: Parameter type families the head embeds.  Unknown spellings fold to other.
TYPE_FAMILIES = (
    "other", "string", "number", "integer", "boolean", "array", "object", "any",
)
_TYPE_INDEX = {name: i for i, name in enumerate(TYPE_FAMILIES)}
MODE_LABELS = ("call", "clarify", "no_call", "missing_function")
SOURCE_LABELS = ("dialogue", "ledger", "enum", "constant", "absent")

#: Closed literal vocabulary of the generative value decoder.  Anything a
#: canonical value needs beyond a query copy must be one of these.  Every
#: printable ASCII punctuation mark is included so JSON containers, paths and
#: escaped strings are not blocked by a missing bracket.
VALUE_LITERALS = tuple("0123456789") + tuple(
    dict.fromkeys(string.punctuation)) + (
    " ", "\t", "true", "false", "null")
_STRING_TYPES = {"str", "string", "text", "char", "character", "enum", "keyword"}
_NUMBER_TYPES = {"number", "float", "double", "decimal", "int", "integer",
                 "long", "short", "byte", "bigint", "uint", "usize", "isize",
                 "i32", "i64", "u32", "u64", "f32", "f64"}
_BOOL_TYPES = {"bool", "boolean"}
_ARRAY_TYPES = {"array", "list", "tuple", "set", "arraylist", "sequence"}
_OBJECT_TYPES = {"object", "dict", "map", "hashmap", "json", "record"}


def _family_key(typ: Any) -> str:
    if isinstance(typ, (list, tuple)):
        typ = typ[0] if typ else ""
    return str(typ or "").strip().lower()


def type_family(decl: Any) -> int:
    """Index into :data:`TYPE_FAMILIES` for one JSON-schema declaration."""
    decl = decl if isinstance(decl, dict) else {}
    typ = _family_key(decl.get("type"))
    if typ in _BOOL_TYPES:
        return _TYPE_INDEX["boolean"]
    if typ in _NUMBER_TYPES:
        return _TYPE_INDEX["integer"] if "int" in typ or typ in (
            "long", "short", "byte", "usize", "isize", "i32", "i64", "u32",
            "u64") else _TYPE_INDEX["number"]
    if typ in _ARRAY_TYPES:
        return _TYPE_INDEX["array"]
    if typ in _OBJECT_TYPES:
        return _TYPE_INDEX["object"]
    if typ in _STRING_TYPES:
        return _TYPE_INDEX["string"]
    if typ:
        return _TYPE_INDEX["other"]
    return _TYPE_INDEX["any"]


def _short(value: Any, limit: int = 24) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit - 1] + "~"


def param_decl_text(name: str, decl: Any, required: bool,
                    include_description: bool = False) -> str:
    """Compact one parameter declaration for the encoder prompt."""
    decl = decl if isinstance(decl, dict) else {}
    typ = decl.get("type") or "any"
    if isinstance(typ, (list, tuple)):
        typ = "|".join(str(t) for t in typ)
    tag = "%s:%s%s" % (name, typ, "*" if required else "")
    enum = decl.get("enum")
    if isinstance(enum, list) and enum:
        tag += "[" + "|".join(_short(x, 16) for x in enum[:6]) + "]"
    default = decl.get("default")
    if default is not None and not isinstance(default, (dict, list)):
        tag += "=" + _short(default, 12)
    if include_description:
        desc = str(decl.get("description") or "").replace("\n", " ").strip()
        if desc and desc.lower() != str(typ).lower():
            tag += " - " + _short(desc, 80)
    return tag + " "


def _tool_desc(fn: dict) -> str:
    desc = str(fn.get("description") or "").replace("\n", " ")
    return desc[:110]


def _tokenize_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc["input_ids"]]
    offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    if len(offsets) != len(ids):
        raise ValueError("tokenizer offsets do not align with ids")
    return ids, offsets


def _normalize_tools(tools: Iterable[Any]) -> list[dict]:
    if isinstance(tools, dict):
        tools = [v[0] if isinstance(v, (tuple, list)) else v
                 for v in tools.values()]
    out = []
    for fn in tools or []:
        if isinstance(fn, (tuple, list)) and fn:
            fn = fn[0]
        if isinstance(fn, dict) and fn.get("name"):
            out.append(fn)
    return out


def _params_of(fn: dict) -> tuple[dict, set]:
    params = fn.get("parameters") or {}
    if not isinstance(params, dict):
        params = {}
    props = params.get("properties") or {}
    if not isinstance(props, dict):
        props = {}
    required = set(params.get("required") or [])
    return props, required


def encode_planner_source(
    tokenizer,
    query: str,
    tools: Iterable[Any],
    max_length: int = 512,
    max_tools: int = 8,
    max_params: int = 10,
    include_param_desc: bool = False,
    max_query_tokens: int | None = None,
) -> dict[str, Any]:
    """Tokenise ``[CLS] query [SEP] tool0 [SEP] tool1 [SEP] ...``.

    The query is tokenised on its own so the pointer's copy span is exact.
    Each tool block records the token span of the tool and of every parameter
    declaration, which is what the pooling heads consume.
    """
    tools = _normalize_tools(tools)[:max_tools]
    query_text = QUERY_PREFIX + (query or "")
    q_ids, q_off = _tokenize_with_offsets(tokenizer, query_text)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    # Keep the query intact up to half the window: the pointer can only copy
    # what is actually present.
    q_cap = max(8, max_length // 2)
    if max_query_tokens:
        q_cap = min(q_cap, int(max_query_tokens))
    q_full_len = len(q_ids)
    # State summaries and previous tool results precede the current user
    # utterance.  Keep both ends: a small head preserves the task/mode prefix
    # and early identifiers, while the tail preserves the actual request.
    if len(q_ids) > q_cap:
        head = min(64, q_cap // 3)
        tail = q_cap - head
        q_ids = q_ids[:head] + q_ids[-tail:]
        q_off = q_off[:head] + q_off[-tail:]

    n_tools = len(tools)
    n_special = 1 + 1 + n_tools  # CLS, SEP after query, one SEP per tool
    budget = max(0, max_length - n_special - len(q_ids))
    per_tool = max(0, budget // max(1, n_tools)) if n_tools else 0

    # Tokenise every piece first so truncation is a pure length decision.
    blocks: list[list[tuple[str, int, list[int]]]] = []
    for i, fn in enumerate(tools):
        pieces: list[tuple[str, int, list[int]]] = []
        head = TOOL_MARK % i + str(fn["name"]) + "("
        pieces.append(("tool", -1, list(tokenizer.encode(head, add_special_tokens=False))))
        props, required = _params_of(fn)
        for p, (pname, decl) in enumerate(list(props.items())[:max_params]):
            text = param_decl_text(pname, decl, pname in required,
                                   include_description=include_param_desc)
            pieces.append(("param", p, list(tokenizer.encode(text, add_special_tokens=False))))
        desc = _tool_desc(fn)
        tail = (") - " + desc) if desc else ")"
        pieces.append(("tool", -1, list(tokenizer.encode(tail, add_special_tokens=False))))
        blocks.append(pieces)

    input_ids: list[int] = [cls_id] + q_ids + [sep_id]
    query_start = 1
    query_end = 1 + len(q_ids)
    tool_spans: list[tuple[int, int] | None] = []
    param_spans: list[list[tuple[int, int] | None]] = []
    truncated = q_full_len > len(q_ids)
    for pieces in blocks:
        start = len(input_ids)
        spans: list[tuple[int, int] | None] = []
        used = 0
        for kind, index, ids in pieces:
            room = max(0, per_tool - used)
            keep = ids[:room]
            if kind == "param":
                while len(spans) <= index:
                    spans.append(None)
                if keep:
                    spans[index] = (len(input_ids), len(input_ids) + len(keep))
            input_ids.extend(keep)
            used += len(keep)
            if used >= per_tool:
                break
        input_ids.append(sep_id)
        tool_spans.append((start, start + used) if used else None)
        param_spans.append(spans)
        if used < sum(len(ids) for _k, _i, ids in pieces):
            truncated = True

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "query_start": query_start,
        "query_end": query_end,
        "query_text": query_text,
        "query_offsets": q_off,
        "tools": tools,
        "tool_spans": tool_spans,
        "param_spans": param_spans,
        "truncated": truncated,
    }


def encode_planner_example(
    tokenizer,
    query: str,
    tools: Iterable[Any],
    max_length: int = 512,
    max_tools: int = 8,
    max_params: int = 10,
    include_param_desc: bool = False,
    max_query_tokens: int | None = None,
) -> dict[str, Any]:
    """Encode one request into the tensors the planner head consumes.

    This is the single prompt builder shared by training and the runtime, so
    the parameter indices used for supervision are exactly the ones used at
    inference.
    """
    enc = encode_planner_source(
        tokenizer, query, tools, max_length=max_length,
        max_tools=max_tools, max_params=max_params,
        include_param_desc=include_param_desc,
        max_query_tokens=max_query_tokens)
    tools = enc["tools"]
    entries_by_tool: list[list[tuple[str, dict, tuple[int, int], bool]]] = []
    for ti, fn in enumerate(tools):
        props, required = _params_of(fn)
        spans = enc["param_spans"][ti]
        entries = []
        for j, pname in enumerate(list(props)[:max_params]):
            span = spans[j] if j < len(spans) else None
            if span is None:
                continue
            entries.append((pname, props[pname], span, pname in required))
        entries_by_tool.append(entries)
    n_src = len(enc["input_ids"])
    T = len(tools)
    P = max((len(e) for e in entries_by_tool), default=0)
    param_token_mask = torch.zeros(T, P, n_src)
    param_type = torch.zeros(T, P, dtype=torch.long)
    param_required = torch.zeros(T, P, dtype=torch.long)
    for ti, entries in enumerate(entries_by_tool):
        for pi, (_pname, decl, (a, b), is_required) in enumerate(entries):
            param_token_mask[ti, pi, a:b] = 1
            param_type[ti, pi] = type_family(decl)
            param_required[ti, pi] = 1 if is_required else 0
    query_mask = torch.zeros(n_src, dtype=torch.bool)
    query_mask[enc["query_start"]:enc["query_end"]] = True
    tool_mask = torch.zeros(T, n_src)
    for ti, span in enumerate(enc["tool_spans"]):
        if span:
            tool_mask[ti, span[0]:span[1]] = 1
    return {
        "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
        "query_mask": query_mask,
        "tool_mask": tool_mask,
        "param_token_mask": param_token_mask,
        "param_type": param_type,
        "param_required": param_required,
        "meta": {
            "tools": tools,
            "param_names": [[e[0] for e in entries]
                            for entries in entries_by_tool],
            # The completion heads read these at runtime as well as in
            # training: a head whose features are absent from the runtime meta
            # can never fire, however well it was trained.
            "param_decls": [[e[1] for e in entries]
                            for entries in entries_by_tool],
            "param_enums": [[list(e[1].get("enum") or [])
                             if isinstance(e[1], dict) else [] for e in entries]
                            for entries in entries_by_tool],
            "param_families": [[type_family(e[1]) for e in entries]
                               for entries in entries_by_tool],
            "query_start": enc["query_start"],
            "query_end": enc["query_end"],
            "query_text": enc["query_text"],
            "query_offsets": enc["query_offsets"],
        },
        "entries_by_tool": entries_by_tool,
        "truncated": enc["truncated"],
    }


# ---------------------------------------------------------------------------
# Value location in the query (training targets) and coercion (inference).
# ---------------------------------------------------------------------------

_BOOL_WORDS = {
    "true": True, "yes": True, "y": True, "on": True, "enabled": True,
    "of course": True, "definitely": True, "absolutely": True, "sure": True,
    "correct": True, "affirmative": True, "include": True,
    "false": False, "no": False, "n": False, "off": False, "disabled": False,
    "nope": False, "negative": False, "incorrect": False, "exclude": False,
}


def _number_pattern(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    text = ("%d" % value) if float(value).is_integer() else repr(float(value))
    if text.startswith("-"):
        sign, text = r"-\s*", text[1:]
    else:
        sign = ""
    body = r"[\s,]?".join(re.escape(ch) if ch != "." else r"\." for ch in text)
    return sign + body


def _candidate_patterns(value: Any) -> list[str]:
    """Regexes (case-insensitive) that could mention ``value`` in the query."""
    if isinstance(value, bool):
        words = [w for w, v in _BOOL_WORDS.items() if v is value]
        return [r"\b%s\b" % re.escape(w) for w in words]
    num = _number_pattern(value)
    if num is not None:
        return [num]
    if isinstance(value, (list, tuple)):
        out = []
        items = [str(x) for x in value if str(x).strip()]
        if len(items) >= 2:
            # Prefer the whole list region over its first element: a pointer to
            # "1" alone would coerce to a one-item array.
            out.append(r"\W*(?:,|and|;)?\W*".join(re.escape(x) for x in items))
            out.append(re.escape(items[0]) + r".{0,60}?" + re.escape(items[-1]))
        out.append(re.escape(", ".join(items)))
        out.append(r"\s*(?:,|and)\s*".join(re.escape(x) for x in items))
        for x in value:
            out.extend(_candidate_patterns(x))
        return [p for p in out if p]
    if isinstance(value, dict):
        out = [re.escape(json.dumps(value, sort_keys=True))]
        for x in value.values():
            out.extend(_candidate_patterns(x))
        return [p for p in out if p]
    text = str(value)
    out = [re.escape(text)]
    stripped = text.strip().strip("'\"")
    if stripped and stripped != text:
        out.append(re.escape(stripped))
    words = [w for w in re.split(r"\s+", stripped) if w]
    if len(words) > 1:
        out.append(r"\W+".join(re.escape(w) for w in words))
    return out


def locate_value_span(
    text: str,
    value: Any,
    used: set[tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Character span of ``value`` inside ``text``, skipping used spans."""
    if value is None or text is None:
        return None
    used = used or set()
    for pattern in _candidate_patterns(value):
        try:
            matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
        except re.error:
            continue
        for match in matches:
            span = (match.start(), match.end())
            if match.end() > match.start() and span not in used:
                return span
    return None


def char_span_to_tokens(
    offsets: Sequence[tuple[int, int]],
    span: tuple[int, int],
) -> tuple[int, int] | None:
    """Inclusive token index range covering a character span."""
    start, end = span
    first = last = None
    for i, (a, b) in enumerate(offsets):
        if b <= start or a >= end:
            continue
        first = i if first is None else first
        last = i
    if first is None or last is None:
        return None
    return first, last


_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
          "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
          "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
          "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
         "seventy": 70, "eighty": 80, "ninety": 90}
_MAGNITUDE_WORDS = {"thousand": 1e3, "million": 1e6, "billion": 1e9,
                    "trillion": 1e12}


def _words_to_number(text: str) -> float | None:
    """Parse additive/multiplicative number words ("two hundred fifty" = 250)."""
    tokens = re.findall(r"[a-z]+|-?\d+(?:\.\d+)?", text.lower())
    total = current = 0.0
    seen = False
    for token in tokens:
        if token in _UNITS:
            current += _UNITS[token]
            seen = True
        elif token in _TENS:
            current += _TENS[token]
            seen = True
        elif token == "hundred":
            current = (current or 1.0) * 100
            seen = True
        elif token in _MAGNITUDE_WORDS:
            total += (current or 1.0) * _MAGNITUDE_WORDS[token]
            current = 0.0
            seen = True
        elif token == "half":
            current += 0.5
            seen = True
        elif token == "quarter":
            current += 0.25
            seen = True
        elif token == "dozen":
            current += 12
            seen = True
        elif token == "and":
            continue
        elif re.fullmatch(r"-?\d+(?:\.\d+)?", token):
            current += float(token)
            seen = True
        elif seen:
            break
    return (total + current) if seen else None


def _first_number(text: str) -> float | None:
    norm = re.sub(r",(?=\d{3}(?!\d))", "", text)
    match = re.search(r"-?\d+(?:\.\d+)?", norm)
    if match:
        value = float(match.group(0))
        tail = norm[match.end():match.end() + 16].lower()
        for word, mult in _MAGNITUDE_WORDS.items():
            if re.match(r"\s*" + word + r"\b", tail):
                value *= mult
                break
        return value
    return _words_to_number(norm)


_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}


def parse_date_span(text: str) -> tuple[int, int, int] | None:
    """Year, month, day from an unambiguous date mention, else None."""
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    m = re.search(
        r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", text)
    if m and m.group(1).lower() in _MONTHS:
        return int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2))
    m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?(?:\s+of)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b",
        text)
    if m and m.group(2).lower() in _MONTHS:
        return int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1))
    return None


def reference_date(context: str):
    """The date a request anchors relative expressions to ("Today is ...")."""
    import datetime as _dt

    if not context:
        return None
    m = re.search(r"today is[^.\n]*?(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})",
                  context, re.IGNORECASE)
    if m and m.group(2).lower() in _MONTHS:
        try:
            return _dt.date(int(m.group(3)), _MONTHS[m.group(2).lower()],
                            int(m.group(1)))
        except ValueError:
            return None
    m = re.search(r"today is[^.\n]*?([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})",
                  context, re.IGNORECASE)
    if m and m.group(1).lower() in _MONTHS:
        try:
            return _dt.date(int(m.group(3)), _MONTHS[m.group(1).lower()],
                            int(m.group(2)))
        except ValueError:
            return None
    return None


def _last_day(year: int, month: int) -> int:
    import calendar
    return calendar.monthrange(year, month)[1]


def _add_months(d, months: int):
    import datetime as _dt
    month = d.month - 1 + months
    year = d.year + month // 12
    month = month % 12 + 1
    day = min(d.day, _last_day(year, month))
    return _dt.date(year, month, day)


def resolve_relative_date(text: str, ref):
    """Resolve a relative date expression against ``ref`` (a date), or None."""
    import datetime as _dt

    if ref is None:
        return None
    low = (text or "").lower().strip()
    weekdays = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
                "friday": 4, "saturday": 5, "sunday": 6}
    if re.search(r"\btoday\b", low):
        return ref
    if re.search(r"\btomorrow\b", low):
        return ref + _dt.timedelta(days=1)
    if re.search(r"\byesterday\b", low):
        return ref - _dt.timedelta(days=1)
    m = re.search(r"(\d+)\s+(day|week|month|year)s?\s+(?:from now|later|after|hence)",
                  low) or re.search(r"in\s+(\d+)\s+(day|week|month|year)s?", low)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        if unit == "day":
            return ref + _dt.timedelta(days=n)
        if unit == "week":
            return ref + _dt.timedelta(weeks=n)
        if unit == "month":
            return _add_months(ref, n)
        return _add_months(ref, 12 * n)
    if re.search(r"\b(last|final)\s+day\s+of\s+(next|this|the)\s+month\b", low) \
            or re.search(r"\bend\s+of\s+(next|this)\s+month\b", low):
        months = 1 if "next" in low else 0
        target = _add_months(ref.replace(day=1), months)
        return target.replace(day=_last_day(target.year, target.month))
    if re.search(r"\bfirst\s+day\s+of\s+(next|this)\s+month\b", low):
        target = _add_months(ref.replace(day=1), 1 if "next" in low else 0)
        return target
    if re.search(r"\bnext\s+week\b", low):
        return ref + _dt.timedelta(weeks=1)
    m = re.search(r"\bnext\s+(%s)\b" % "|".join(weekdays), low)
    if m:
        target = weekdays[m.group(1)]
        delta = (target - ref.weekday()) % 7 or 7
        return ref + _dt.timedelta(days=delta)
    m = re.search(r"\b(last|final)\s+day\s+of\s+([A-Za-z]+)\s+(\d{4})", low)
    if m and m.group(2) in _MONTHS:
        year, month = int(m.group(3)), _MONTHS[m.group(2)]
        return _dt.date(year, month, _last_day(year, month))
    return None


def _decl_hint(decl: dict, *words: str) -> bool:
    text = " ".join(str(decl.get(k) or "") for k in (
        "description", "format", "title")).lower()
    return any(w in text for w in words)


def coerce_value(text: str, decl: Any = None, context: str | None = None) -> Any:
    """Deterministic normalisation of a copied span to the declared type.

    ``context`` is the full request text: relative dates ("last day of next
    month") need the date the request anchors to ("Today is ...").
    """
    decl = decl if isinstance(decl, dict) else {}
    raw = (text or "").strip().strip("'\"").strip()
    raw = raw.strip(" .,;:")
    if not raw:
        return None
    enum = decl.get("enum")
    if isinstance(enum, list) and enum:
        low = re.sub(r"[_\-\s]+", " ", raw.lower())
        for item in enum:
            if re.sub(r"[_\-\s]+", " ", str(item).lower()) == low:
                return item
        for item in enum:
            item_low = re.sub(r"[_\-\s]+", " ", str(item).lower())
            if item_low in low or low in item_low:
                return item
        best = max(enum, key=lambda x: difflib.SequenceMatcher(
            None, str(x).lower(), low).ratio())
        if difflib.SequenceMatcher(None, str(best).lower(), low).ratio() >= 0.6:
            return best
    fam = TYPE_FAMILIES[type_family(decl)]
    if fam == "boolean":
        low = raw.lower()
        for word, val in _BOOL_WORDS.items():
            if re.search(r"\b%s\b" % re.escape(word), low):
                return val
        return True if low in ("1", "true") else False if low in ("0", "false") else None
    if fam in ("number", "integer"):
        if "%" in raw and _decl_hint(
                decl, "percent", "percentage", "ratio", "fraction", "discount",
                "rate", "probability", "share"):
            num = _first_number(raw.rstrip("%"))
            return None if num is None else num / 100.0
        num = _first_number(raw)
        if num is None:
            return None
        return int(round(num)) if fam == "integer" else num
    if fam == "array":
        items = decl.get("items") if isinstance(decl.get("items"), dict) else {}
        body = raw.strip("[]()")
        parts = [p for p in re.split(r"\s*(?:,|;|\band\b)\s*", body) if p]
        out = [coerce_value(p, items, context) for p in parts]
        out = [v for v in out if v is not None]
        return out or None
    if fam == "object":
        try:
            return json.loads(raw)
        except Exception:
            return None
    if _decl_hint(decl, "date", "day", "deadline", "birthday", "yyyy",
                  "-mm-"):
        parsed = parse_date_span(raw)
        if parsed is None:
            rel = resolve_relative_date(raw, reference_date(context or ""))
            if rel is not None:
                parsed = (rel.year, rel.month, rel.day)
        if parsed:
            return "%04d-%02d-%02d" % parsed
    return raw


def values_equal(got: Any, gold: Any, decl: Any = None) -> bool:
    """Type-aware equality used by both held-out and BFCL metrics."""
    if got is None:
        return gold is None or gold == ""
    if isinstance(gold, bool):
        return isinstance(got, bool) and got == gold
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        try:
            return abs(float(got) - float(gold)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(gold, (list, tuple)):
        if not isinstance(got, (list, tuple)) or len(got) != len(gold):
            return False
        return all(values_equal(a, b) for a, b in zip(got, gold))
    if isinstance(gold, dict):
        if not isinstance(got, dict) or set(got) != set(gold):
            return False
        return all(values_equal(got[k], gold[k]) for k in gold)
    return str(got).strip().lower() == str(gold).strip().lower()


# ---------------------------------------------------------------------------
# The head.
# ---------------------------------------------------------------------------

@dataclass
class FunctionPlannerConfig:
    enc_dim: int = 768
    hidden: int = 384
    param_dim: int = 128
    span_dim: int = 256
    max_tools: int = 8
    max_params: int = 10
    max_calls: int = 3
    max_enum_values: int = 8
    max_spans: int = 8
    max_actions: int = 16
    value_hidden: int = 256
    value_layers: int = 2
    dropout: float = 0.1


def load_head_state(head: nn.Module, state: dict) -> tuple[list[str], list[str], list[str]]:
    """Load a planner checkpoint, dropping shape-mismatched tensors.

    ``strict=False`` still raises on a size mismatch (an old checkpoint whose
    action vocabulary was shorter, or a pointer with a different span count).
    Such a tensor is dropped, reported, and the caller disables that path.
    """
    own = head.state_dict()
    keep = {k: v for k, v in state.items()
            if k not in own or tuple(own[k].shape) == tuple(v.shape)}
    dropped = sorted(k for k in state if k not in keep)
    missing, unexpected = head.load_state_dict(keep, strict=False)
    return list(missing), list(unexpected), dropped


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``x`` [B, S, H] over ``mask`` [B, S] (or [B, T, S])."""
    if mask.dim() == 2:
        w = mask.to(x.dtype).unsqueeze(-1)
        return (x * w).sum(1) / w.sum(1).clamp(min=1.0)
    w = mask.to(x.dtype)
    return torch.einsum("bsh,bts->bth", x, w) / w.sum(-1).clamp(min=1.0).unsqueeze(-1)


def _masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Max of ``x`` [B, S, H] over ``mask`` [B, T, S] -> [B, T, H].

    Empty rows are zeroed rather than left at a huge negative sentinel: the
    sentinel would overflow the following linear layer and poison the loss.
    """
    keep = mask.to(torch.bool).unsqueeze(-1)  # [B,T,S,1]
    scores = x.unsqueeze(1).masked_fill(~keep, -1e4)
    out = scores.max(dim=2).values
    return out * keep.any(dim=2).to(out.dtype)


class FunctionPlannerHead(nn.Module):
    """Selection + multiplicity + argument pointer heads over frozen encoder states."""

    def __init__(self, cfg: FunctionPlannerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FunctionPlannerConfig()
        c = self.cfg
        self.q_proj = nn.Linear(c.enc_dim, c.hidden)
        self.mode_head = nn.Linear(c.hidden, len(MODE_LABELS))
        # Source class for each argument slot: where the decoder should copy
        # the value from (dialogue, typed ledger, enum, constant, absent).
        self.source_head = nn.Linear(c.hidden, len(SOURCE_LABELS))
        # Mean + max pooling keeps both the gist and the single most
        # discriminative schema token (often the tool name).
        self.t_proj = nn.Linear(2 * c.enc_dim, c.hidden)
        self.tool_mlp = nn.Sequential(
            nn.Linear(3 * c.hidden, c.hidden), nn.GELU(),
            nn.Dropout(c.dropout), nn.Linear(c.hidden, 1))
        self.slot_emb = nn.Embedding(c.max_calls, c.hidden)
        self.slot_mlp = nn.Sequential(
            nn.Linear(3 * c.hidden, c.hidden), nn.GELU(),
            nn.Dropout(c.dropout))
        self.active_head = nn.Linear(c.hidden, 1, bias=True)
        # Global call-count head: how many calls the full plan needs.  Active
        # slots are independent, so extras (e.g. get_user_details) are common;
        # a count prediction lets decode keep only the best K calls.
        self.count_head = nn.Linear(c.hidden, c.max_calls + 1)
        self.param_proj = nn.Linear(c.enc_dim, c.param_dim)
        self.type_emb = nn.Embedding(len(TYPE_FAMILIES), c.param_dim)
        self.req_emb = nn.Embedding(2, c.param_dim)
        self.param_to_hidden = nn.Linear(c.param_dim, c.hidden)
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * c.hidden + 3 * c.param_dim, c.hidden), nn.GELU(),
            nn.Dropout(c.dropout))
        self.presence_head = nn.Linear(c.hidden, 1, bias=True)
        # Value completion for arguments the pointer cannot copy: an enum
        # classifier (last class = "no enum value") and a boolean polarity.
        self.enum_head = nn.Linear(c.hidden, c.max_enum_values + 1)
        self.bool_head = nn.Linear(c.hidden, 1)
        # Multi-span pointer: one start/end pair per copyable mention.
        self.span_emb = nn.Embedding(c.max_spans, c.hidden)
        self.span_gate = nn.Linear(c.hidden, 1)
        # Generative value decoder: actions are either "copy span k" or one
        # literal from a closed vocabulary, ending with STOP.
        n_actions = 1 + c.max_spans + len(VALUE_LITERALS) + 1
        self.action_emb = nn.Embedding(n_actions, c.value_hidden)
        self.action_cond = nn.Linear(c.hidden, c.value_hidden)
        self.action_rnn = nn.GRU(
            c.value_hidden, c.value_hidden, num_layers=c.value_layers,
            batch_first=True)
        self.action_out = nn.Linear(c.value_hidden, n_actions)
        self.start_key = nn.Linear(c.enc_dim, c.span_dim)
        self.end_key = nn.Linear(c.enc_dim, c.span_dim)
        self.start_query = nn.Linear(c.hidden, c.span_dim)
        self.end_query = nn.Linear(c.hidden, c.span_dim)

    def forward(
        self,
        enc_hidden: torch.Tensor,
        query_mask: torch.Tensor,
        tool_mask: torch.Tensor,
        param_token_mask: torch.Tensor,
        param_type: torch.Tensor,
        param_required: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return selection, multiplicity, presence and pointer logits.

        Shapes: ``enc_hidden`` [B,S,H], ``query_mask`` [B,S],
        ``tool_mask`` [B,T,S], ``param_token_mask`` [B,T,P,S],
        ``param_type``/``param_required`` [B,T,P].
        """
        c = self.cfg
        q_vec = _masked_mean(enc_hidden, query_mask)
        th = self.t_proj(torch.cat([
            _masked_mean(enc_hidden, tool_mask),
            _masked_max(enc_hidden, tool_mask),
        ], dim=-1))
        qh = self.q_proj(q_vec)

        tool_logits = self.tool_mlp(torch.cat(
            [qh.unsqueeze(1).expand(-1, th.shape[1], -1), th,
             qh.unsqueeze(1).expand(-1, th.shape[1], -1) * th],
            dim=-1)).squeeze(-1)

        slot = self.slot_emb.weight.view(1, 1, c.max_calls, c.hidden)
        slot_in = torch.cat([
            th.unsqueeze(2).expand(-1, -1, c.max_calls, -1),
            qh.unsqueeze(1).unsqueeze(1).expand(
                -1, th.shape[1], c.max_calls, -1),
            slot.expand(th.shape[0], th.shape[1], -1, -1),
        ], dim=-1)
        slot_state = self.slot_mlp(slot_in)  # [B,T,S,Hd]
        active_logits = self.active_head(slot_state).squeeze(-1)

        # Pool parameter spans directly: [B,T,P,S] x [B,S,H] -> [B,T,P,H].
        p_mask = param_token_mask
        p_vec = torch.einsum("bsh,btps->btph", enc_hidden,
                             p_mask.to(enc_hidden.dtype))
        p_vec = p_vec / p_mask.to(enc_hidden.dtype).sum(-1,
                                                        keepdim=True).clamp(min=1.0)
        ph = self.param_proj(p_vec)  # [B,T,P,Pd]
        type_e = self.type_emb(param_type.clamp(min=0))
        req_e = self.req_emb(param_required.clamp(min=0).long())

        slot_e = slot_state.unsqueeze(3).expand(-1, -1, -1, ph.shape[2], -1)
        ph_e = ph.unsqueeze(2).expand(-1, -1, c.max_calls, -1, -1)
        type_e = type_e.unsqueeze(2).expand(-1, -1, c.max_calls, -1, -1)
        req_e = req_e.unsqueeze(2).expand(-1, -1, c.max_calls, -1, -1)
        pair_in = torch.cat([
            slot_e, ph_e, slot_e * self.param_to_hidden(ph_e), type_e, req_e,
        ], dim=-1)
        p_state = self.pair_mlp(pair_in)
        presence_logits = self.presence_head(p_state).squeeze(-1)
        enum_logits = self.enum_head(p_state)
        bool_logits = self.bool_head(p_state).squeeze(-1)

        q_start = self.start_key(enc_hidden)
        q_end = self.end_key(enc_hidden)
        p_start = self.start_query(
            p_state.unsqueeze(4) + self.span_emb.weight.view(
                1, 1, 1, 1, c.max_spans, c.hidden))
        p_end = self.end_query(
            p_state.unsqueeze(4) + self.span_emb.weight.view(
                1, 1, 1, 1, c.max_spans, c.hidden))
        scale = math.sqrt(c.span_dim)
        start_logits = torch.einsum(
            "bqd,btspkd->btspkq", q_start, p_start) / scale
        end_logits = torch.einsum(
            "bqd,btspkd->btspkq", q_end, p_end) / scale
        span_gate_logits = self.span_gate(
            p_state.unsqueeze(4) + self.span_emb.weight.view(
                1, 1, 1, 1, c.max_spans, c.hidden)).squeeze(-1)
        if c.max_spans == 1:
            start_logits = start_logits.squeeze(4)
            end_logits = end_logits.squeeze(4)
        return {
            "mode_logits": self.mode_head(qh),
            "source_logits": self.source_head(p_state),
            "tool_logits": tool_logits,
            "active_logits": active_logits,
            "count_logits": self.count_head(qh),
            "presence_logits": presence_logits,
            "enum_logits": enum_logits,
            "bool_logits": bool_logits,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "span_gate_logits": span_gate_logits,
            "p_state": p_state,
        }

    def action_logits(
        self,
        p_state: torch.Tensor,
        action_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Next-action logits for every parameter state.

        ``p_state`` [B,T,S,P,H] and ``action_ids`` [B,T,S,P,L] (previous
        actions, starting with BOS=0) -> [B,T,S,P,L,A].
        """
        cond = self.action_cond(p_state)
        emb = self.action_emb(action_ids) + cond.unsqueeze(-2)
        shape = emb.shape
        out, _ = self.action_rnn(emb.reshape(-1, shape[-2], shape[-1]))
        return self.action_out(out).reshape(*shape[:-1], self.action_out.out_features)


def planner_loss(
    outputs: dict[str, torch.Tensor],
    active: torch.Tensor,
    active_mask: torch.Tensor,
    presence: torch.Tensor,
    presence_mask: torch.Tensor,
    span_start: torch.Tensor,
    span_end: torch.Tensor,
    query_mask: torch.Tensor,
    enum_target: torch.Tensor | None = None,
    bool_target: torch.Tensor | None = None,
    span_gate: torch.Tensor | None = None,
    mode_target: torch.Tensor | None = None,
    source_target: torch.Tensor | None = None,
    w_mode: float = 1.0,
    w_source: float = 0.5,
    w_active: float = 1.0,
    active_pos_weight: float = 1.0,
    w_count: float = 1.0,
    tool_pos_weight: float = 1.0,
    w_stop: float = 0.0,
    w_presence: float = 1.0,
    presence_pos_weight: float = 1.0,
    w_span: float = 2.0,
    w_tool: float = 0.5,
    w_list: float = 0.5,
    w_enum: float = 1.0,
    w_bool: float = 0.5,
    w_gate: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Multi-task loss: BCE for decisions, CE for the two pointers."""
    def _bce(logits, target, mask, pos_weight=None):
        raw = F.binary_cross_entropy_with_logits(
            logits, target, reduction="none", pos_weight=pos_weight) * mask
        return raw.sum() / mask.sum().clamp(min=1.0)

    pw = (active.new_tensor(float(active_pos_weight))
          if active_pos_weight and float(active_pos_weight) != 1.0 else None)
    loss_active = _bce(outputs["active_logits"], active, active_mask, pw)
    stop_mask = active_mask * (1.0 - active)
    if w_stop:
        # Only the first slot after a tool's last true call is a *stop*
        # decision.  Weighting every negative (including unselected tools)
        # shifted the global active bias and dropped true calls; mask just
        # the stop slot so a true call's confidence is untouched.
        pos = active * active_mask
        has_pos = pos.sum(-1) > 0
        last_pos = torch.zeros(pos.shape[:-1], dtype=torch.long,
                               device=pos.device)
        for slot in range(pos.shape[-1]):
            at = torch.full_like(last_pos, slot)
            last_pos = torch.where(pos[..., slot] > 0, at, last_pos)
        stop_slot = (last_pos + 1).clamp(max=pos.shape[-1] - 1)
        sm = torch.zeros_like(pos)
        sm.scatter_(-1, stop_slot.unsqueeze(-1),
                    has_pos.unsqueeze(-1).to(pos.dtype))
        stop_mask = sm * active_mask * (1.0 - active)
        loss_stop = _bce(outputs["active_logits"], active, stop_mask)
    else:
        loss_stop = loss_active.new_zeros(())
    if w_count and outputs.get("count_logits") is not None:
        count_target = (active * active_mask).sum((1, 2)).long()
        count_target = count_target.clamp(
            max=outputs["count_logits"].shape[-1] - 1)
        loss_count = F.cross_entropy(outputs["count_logits"], count_target)
    else:
        loss_count = loss_active.new_zeros(())
    tpw = (active.new_tensor(float(tool_pos_weight))
           if tool_pos_weight and float(tool_pos_weight) != 1.0 else None)
    loss_tool = _bce(
        outputs["tool_logits"],
        ((active * active_mask).sum(-1) > 0).to(active.dtype),
        active_mask.any(-1).to(active.dtype), tpw)
    # Listwise term: softmax competition over the offered tools.  For one
    # present tool this is ordinary CE; for a multi-call plan it is a multi-
    # positive listwise loss (logsumexp all - logsumexp present), which
    # pushes confusable siblings below the true tools instead of only
    # teaching an independent per-tool threshold.
    tool_present = (active * active_mask).sum(-1) > 0  # [B,T]
    valid_tool = active_mask.any(-1)  # [B,T]
    any_tool = (valid_tool.any(-1) & tool_present.any(-1))
    if bool(any_tool.any()):
        logits = outputs["tool_logits"].masked_fill(~valid_tool, -1e9)
        lse_all = torch.logsumexp(logits, dim=-1)
        lse_pos = torch.logsumexp(
            logits.masked_fill(~tool_present, -1e9), dim=-1)
        loss_list = (lse_all - lse_pos)[any_tool].mean()
    else:
        loss_list = outputs["tool_logits"].new_zeros(())
    ppw = (presence.new_tensor(float(presence_pos_weight))
           if presence_pos_weight and float(presence_pos_weight) != 1.0 else None)
    loss_presence = _bce(outputs["presence_logits"], presence, presence_mask, ppw)
    start, end = outputs["start_logits"], outputs["end_logits"]
    if start.dim() == 5:  # single-span layout [B,T,S,P,Q]
        start, end = start.unsqueeze(4), end.unsqueeze(4)
    if span_start.dim() == 4:  # [B,T,S,P]: one span per parameter
        if start.shape[-2] == 1:
            span_start = span_start.unsqueeze(-1)
            span_end = span_end.unsqueeze(-1)
        else:
            # A single-span target against a multi-span pointer trains only
            # the first head; the other heads carry no target.
            start_t = start.new_full(start.shape[:-1], -100, dtype=torch.long)
            end_t = start.new_full(start.shape[:-1], -100, dtype=torch.long)
            start_t[..., 0] = span_start
            end_t[..., 0] = span_end
            span_start, span_end = start_t, end_t
    qmask = query_mask
    for _ in range(4):
        qmask = qmask.unsqueeze(1)
    neg = torch.finfo(start.dtype).min
    start = start.masked_fill(~qmask, neg)
    end = end.masked_fill(~qmask, neg)
    qn = start.shape[-1]
    # A batch with no pointer targets contributes nothing to this branch; use
    # a plain zero rather than `masked.sum() * 0` (the huge negative mask can
    # overflow to -inf and make -inf * 0 a NaN forward value).
    zero = start.new_zeros(())
    loss_start = (F.cross_entropy(
        start.reshape(-1, qn), span_start.reshape(-1), ignore_index=-100)
        if bool((span_start != -100).any()) else zero)
    loss_end = (F.cross_entropy(
        end.reshape(-1, qn), span_end.reshape(-1), ignore_index=-100)
        if bool((span_end != -100).any()) else zero)
    # Value completion: enum class (last class = no enum value) and boolean
    # polarity, both only where a target exists.
    n_enum = outputs["enum_logits"].shape[-1]
    loss_gate = (_bce(outputs["span_gate_logits"], span_gate,
                      presence_mask.unsqueeze(-1).expand_as(span_gate))
                 if span_gate is not None
                 and outputs.get("span_gate_logits") is not None
                 else outputs["tool_logits"].new_zeros(()))
    loss_enum = (F.cross_entropy(
        outputs["enum_logits"].reshape(-1, n_enum), enum_target.reshape(-1),
        ignore_index=-100)
        if enum_target is not None and bool((enum_target != -100).any())
        else outputs["enum_logits"].new_zeros(()))
    bool_mask = (bool_target != -100) if bool_target is not None \
        else None
    loss_bool = (F.binary_cross_entropy_with_logits(
        outputs["bool_logits"], bool_target.float().clamp(min=0),
        reduction="none") * bool_mask.float()).sum() / bool_mask.float().sum(
            ).clamp(min=1.0) if bool_mask is not None else \
        outputs["bool_logits"].new_zeros(())
    total = (w_active * loss_active + float(w_count) * loss_count
             + float(w_stop) * loss_stop
             + w_presence * loss_presence
             + w_span * (loss_start + loss_end) + w_tool * loss_tool
             + w_list * loss_list + w_enum * loss_enum + w_bool * loss_bool
             + w_gate * loss_gate)
    loss_mode = outputs["mode_logits"].new_zeros(())
    if mode_target is not None:
        valid_mode = mode_target >= 0
        if bool(valid_mode.any()):
            loss_mode = F.cross_entropy(
                outputs["mode_logits"], mode_target.to(torch.long),
                ignore_index=-1)
            total = total + w_mode * loss_mode
    loss_source = outputs["source_logits"].new_zeros(())
    if source_target is not None:
        valid_source = source_target >= 0
        if bool(valid_source.any()):
            loss_source = F.cross_entropy(
                outputs["source_logits"].reshape(
                    -1, outputs["source_logits"].shape[-1]),
                source_target.to(torch.long).reshape(-1),
                ignore_index=-100)
            total = total + w_source * loss_source
    return {
        "loss": total,
        "mode": loss_mode.detach(),
        "source": loss_source.detach(),
        "active": loss_active.detach(),
        "tool": loss_tool.detach(),
        "list": loss_list.detach(),
        "presence": loss_presence.detach(),
        "start": loss_start.detach(),
        "end": loss_end.detach(),
        "enum": loss_enum.detach(),
        "bool": loss_bool.detach(),
        "gate": loss_gate.detach(),
    }


def _best_span(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    max_len: int = 64,
    top: int = 5,
) -> tuple[int, int] | None:
    n = start_logits.shape[-1]
    if n == 0:
        return None
    s_vals, s_idx = torch.topk(start_logits, k=min(top, n))
    e_vals, e_idx = torch.topk(end_logits, k=min(top, n))
    best = None
    best_score = -float("inf")
    for si, sv in zip(s_idx.tolist(), s_vals.tolist()):
        for ei, ev in zip(e_idx.tolist(), e_vals.tolist()):
            if ei < si or ei - si + 1 > max_len:
                continue
            if sv + ev > best_score:
                best_score = sv + ev
                best = (si, ei)
    return best


def _select_spans(
    start_row: torch.Tensor,
    end_row: torch.Tensor,
    query_start: int,
    query_end: int,
    gate: torch.Tensor | None = None,
    max_len: int = 64,
) -> list[tuple[int, int] | None]:
    """Token span for each pointer head, indexed by head.

    The result is never compacted or sorted: ``COPY k`` in the action
    vocabulary means "what head k selected", which is exactly what the
    training targets taught.  A head that was gated off or overlapped keeps
    its slot as ``None`` so later copy indices do not shift.  The first head
    is always allowed: a gate that is still uncertain early in training must
    not suppress every span.
    """
    spans: list[tuple[int, int] | None] = []
    used: list[tuple[int, int]] = []
    for k in range(start_row.shape[0]):
        if k > 0 and gate is not None and float(gate[k].detach()) < 0.5:
            spans.append(None)
            continue
        span = _best_span(start_row[k, query_start:query_end],
                          end_row[k, query_start:query_end], max_len=max_len)
        if span is None or any(
                not (span[1] < a or span[0] > b) for a, b in used):
            spans.append(None)
            continue
        spans.append(span)
        used.append(span)
    return spans


def _action_text(actions, span_texts, max_spans: int) -> str | None:
    out = []
    for a in actions:
        a = int(a)
        if 1 <= a <= max_spans:
            k = a - 1
            if k >= len(span_texts) or span_texts[k] is None:
                return None
            out.append(span_texts[k])
        elif 1 + max_spans <= a < 1 + max_spans + len(VALUE_LITERALS):
            out.append(VALUE_LITERALS[a - 1 - max_spans])
    return "".join(out)


def _decode_actions_batch(head, p_states, span_texts, max_actions):
    """Greedy action sequences for N parameter states in parallel.

    ``span_texts[i][k]`` is head k's copied text (or None): copy actions are
    masked exactly where the pointer produced nothing, so an action can never
    silently refer to a different span.
    """
    N = p_states.shape[0]
    if N == 0:
        return []
    K = head.cfg.max_spans
    stop = 1 + K + len(VALUE_LITERALS)
    device = p_states.device
    seq = torch.zeros(N, 1, 1, 1, 1, dtype=torch.long, device=device)
    ps = p_states.view(N, 1, 1, 1, -1)
    done = torch.zeros(N, dtype=torch.bool, device=device)
    out: list[list[int]] = [[] for _ in range(N)]
    logps: list[list[float]] = [[] for _ in range(N)]
    for step in range(max_actions):
        logits = head.action_logits(ps, seq)[:, 0, 0, 0, -1].float()
        for i in range(N):
            for k in range(K):
                if k >= len(span_texts[i]) or span_texts[i][k] is None:
                    logits[i, 1 + k] = -1e9
            if step == 0:
                logits[i, stop] = -1e9
        # Mask before normalising: a masked action must not contribute
        # probability mass to the reported sequence confidence.
        log_probs = torch.log_softmax(logits, dim=-1)
        choice = logits.argmax(-1)
        for i in range(N):
            if bool(done[i]):
                continue
            a = int(choice[i])
            if a == stop:
                done[i] = True
                continue
            out[i].append(a)
            logps[i].append(float(log_probs[i, a].detach()))
        if bool(done.all()):
            break
        seq = torch.cat([seq, choice.view(N, 1, 1, 1, 1)], dim=-1)
    return [
        (acts, (sum(lp) / len(lp)) if (lp and bool(done[i]))
         else -float("inf"))
        for i, (acts, lp) in enumerate(zip(out, logps))
    ]


def _value_matches_type(value: Any, decl: Any) -> bool:
    """Whether ``value`` has the family the declaration promises."""
    fam = TYPE_FAMILIES[type_family(decl)]
    if value is None:
        return False
    if fam == "array":
        return isinstance(value, list)
    if fam == "object":
        return isinstance(value, dict)
    if fam == "boolean":
        return isinstance(value, bool)
    if fam in ("number", "integer"):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if fam == "string":
        return isinstance(value, str)
    return True


def _assemble_array(texts: Sequence[str], decl: dict, context: str) -> list | None:
    """Reassemble one array from several copied spans.

    A span may hold the whole list ("1, 2 and 3") or a single item ("2"); try
    the array declaration first so a full-list span is not reduced to its
    first item, then the item declaration.
    """
    items_decl = decl.get("items") if isinstance(decl.get("items"), dict) else {}
    vals: list[Any] = []
    for text in texts:
        whole = coerce_value(text, decl, context=context)
        if isinstance(whole, list) and len(whole) > 1:
            vals.extend(whole)
            continue
        item = coerce_value(text, items_decl, context=context)
        if isinstance(item, list):
            vals.extend(item)
        elif item is not None:
            vals.append(item)
    return vals or None


def _choose_argument_value(
    action_text: str | None,
    span_texts: Sequence[str | None],
    decl: dict,
    context: str,
    actions: Sequence[int] | None = None,
) -> Any:
    """Pick the value for one parameter from the decoder and pointer paths.

    Order is deliberate: for an array the decoder's own span selection is
    assembled first (it chose which mentions compose the value); then a
    grounded action sequence that coerces to the declared type; then a
    multi-span array from every pointer span; then the first pointer span.
    An action sequence of the wrong shape can never displace a value the
    pointer actually copied.
    """
    texts = [t for t in span_texts if t]
    fam = TYPE_FAMILIES[type_family(decl)]
    if fam == "array" and actions:
        chosen = [span_texts[a - 1] for a in actions
                  if 1 <= a <= len(span_texts) and span_texts[a - 1]]
        if len(chosen) > 1:
            value = _assemble_array(chosen, decl, context)
            if value is not None:
                return value
    if action_text:
        value = coerce_value(action_text, decl, context=context)
        if value is not None and _value_matches_type(value, decl):
            return value
    if fam == "array" and len(texts) > 1:
        value = _assemble_array(texts, decl, context)
        if value is not None:
            return value
    if texts:
        value = coerce_value(texts[0], decl, context=context)
        if value is not None:
            return value
    if action_text:
        value = coerce_value(action_text, decl, context=context)
        if value is not None:
            return value
    return None


def canonical_calls(calls) -> list[dict[str, Any]]:
    """Normalise both runtime mapping calls and raw {name,args} labels."""
    out: list[dict[str, Any]] = []
    for item in calls or []:
        if not isinstance(item, dict):
            continue
        if "name" in item:
            out.append({"name": str(item["name"]),
                        "args": dict(item.get("args") or {})})
        else:
            for name, args in item.items():
                out.append({"name": str(name),
                            "args": dict(args or {}) if isinstance(args, dict)
                            else args})
    return out


def calls_equal(a, b) -> bool:
    """Compare call sets the way the BFCL multi-turn checker does.

    Call order is ignored; duplicate calls are multiset elements.
    """
    import json as _json
    ca = canonical_calls(a)
    cb = canonical_calls(b)
    if len(ca) != len(cb):
        return False

    def key(c):
        return (c.get("name"), _json.dumps(c.get("args") or {},
                                           sort_keys=True, default=str))

    return sorted(map(key, ca)) == sorted(map(key, cb))


def decode_planner_calls(
    outputs: dict[str, torch.Tensor],
    meta: Sequence[dict[str, Any]],
    call_threshold: float = 0.5,
    presence_threshold: float = 0.5,
    max_span_tokens: int = 64,
    enum_threshold: float = 0.5,
    bool_threshold: float = 0.5,
    head=None,
    use_gate: bool = True,
    action_min_logprob: float = -0.5,
) -> list[list[dict[str, Any]]]:
    """Turn planner logits into calls: multi-span pointer + value actions."""
    active = torch.sigmoid(outputs["active_logits"]).cpu()
    counts = (outputs.get("count_logits").argmax(-1).cpu()
              if outputs.get("count_logits") is not None else None)
    # With an explicit call-count head the top-K cap suppresses extras, so a
    # lower active threshold only improves recall (measured .5 -> .2 on
    # reachable-200: exact .85 -> .87, call presence .965 -> .99).
    eff_call_threshold = (min(float(call_threshold), 0.2)
                          if counts is not None else float(call_threshold))
    tool_logits = (outputs["tool_logits"].detach().float().cpu()
                   if outputs.get("tool_logits") is not None else None)
    presence = torch.sigmoid(outputs["presence_logits"]).cpu()
    start = outputs["start_logits"].detach().float().cpu()
    end = outputs["end_logits"].detach().float().cpu()
    gate = (torch.sigmoid(outputs["span_gate_logits"]).cpu()
            if use_gate and outputs.get("span_gate_logits") is not None
            else None)
    enum_probs = (torch.softmax(outputs["enum_logits"].float(), -1).cpu()
                  if outputs.get("enum_logits") is not None else None)
    bool_prob = (torch.sigmoid(outputs["bool_logits"].float()).cpu()
                 if outputs.get("bool_logits") is not None else None)
    p_state = outputs.get("p_state")

    jobs = []
    arg_maps: dict[tuple[int, int, int], dict[str, Any]] = {}
    for b, m in enumerate(meta):
        tools = m["tools"]
        query_start = int(m["query_start"])
        query_end = int(m["query_end"])
        offsets = m["query_offsets"]
        query_text = m["query_text"]
        param_names = m.get("param_names") or []
        param_decls = m.get("param_decls") or []
        param_enums = m.get("param_enums") or []
        param_families = m.get("param_families") or []
        for ti, fn in enumerate(tools):
            props, required = _params_of(fn)
            pnames = (param_names[ti] if ti < len(param_names)
                      else list(props)[:presence.shape[3]])
            for slot in range(active.shape[2]):
                if float(active[b, ti, slot]) < eff_call_threshold:
                    break
                key = (b, ti, slot)
                arg_maps[key] = {}
                for pi, pname in enumerate(pnames):
                    if float(presence[b, ti, slot, pi]) < presence_threshold:
                        continue
                    decl = props.get(pname)
                    if decl is None and ti < len(param_decls) \
                            and pi < len(param_decls[ti]):
                        decl = param_decls[ti][pi]
                    sr = start[b, ti, slot, pi]
                    er = end[b, ti, slot, pi]
                    if sr.dim() == 1:
                        sr, er = sr.unsqueeze(0), er.unsqueeze(0)
                        g = None
                    else:
                        g = gate[b, ti, slot, pi] if gate is not None else None
                    spans = _select_spans(sr, er, query_start, query_end, g,
                                          max_span_tokens)
                    # Head-indexed, with None for a gated/overlapping head:
                    # the action vocabulary's COPY k refers to head k.
                    texts: list[str | None] = [None] * len(spans)
                    for k, span in enumerate(spans):
                        if span is None:
                            continue
                        tok_s, tok_e = span
                        if tok_e < len(offsets):
                            texts[k] = query_text[offsets[tok_s][0]:
                                                  offsets[tok_e][1]]
                    jobs.append({"b": b, "ti": ti, "slot": slot, "pi": pi,
                                 "texts": texts, "decl": decl,
                                 "pname": pname})

    action_texts: list[str | None] = [None] * len(jobs)
    action_seqs: list[list[int] | None] = [None] * len(jobs)
    if head is not None and p_state is not None and jobs:
        ps = torch.stack([p_state[j["b"], j["ti"], j["slot"], j["pi"]]
                          for j in jobs])
        actions = _decode_actions_batch(
            head, ps, [j["texts"] for j in jobs], head.cfg.max_actions)
        for idx, (acts, mean_logp) in enumerate(actions):
            # A pure-literal sequence, or one the decoder is unsure about, is
            # not a grounded composition: the pointer value stays.
            if not any(1 <= a <= head.cfg.max_spans for a in acts):
                continue
            if mean_logp < action_min_logprob:
                continue
            action_seqs[idx] = acts
            action_texts[idx] = _action_text(
                acts, jobs[idx]["texts"], head.cfg.max_spans)

    for job, atext, aseq in zip(jobs, action_texts, action_seqs):
        b, ti, slot, pi = job["b"], job["ti"], job["slot"], job["pi"]
        decl = job["decl"] if isinstance(job["decl"], dict) else {}
        query_text = meta[b]["query_text"]
        value = _choose_argument_value(
            atext, job["texts"], decl, query_text, actions=aseq)
        if value is None and enum_probs is not None:
            enums = (meta[b].get("param_enums") or [])
            if ti < len(enums) and pi < len(enums[ti]) and enums[ti][pi]:
                probs = enum_probs[b, ti, slot, pi]
                idx = int(probs.argmax())
                # The last class means "no enum value": never index the enum
                # list with it, even when the schema lists more values than
                # the head has classes.
                if idx < min(len(enums[ti][pi]), probs.shape[0] - 1) and \
                        float(probs[idx]) >= enum_threshold:
                    value = enums[ti][pi][idx]
        if value is None and bool_prob is not None:
            fams = (meta[b].get("param_families") or [])
            if ti < len(fams) and pi < len(fams[ti]) \
                    and fams[ti][pi] == _TYPE_INDEX["boolean"]:
                p_true = float(bool_prob[b, ti, slot, pi])
                if max(p_true, 1.0 - p_true) >= bool_threshold:
                    value = p_true >= 0.5
        if value is not None:
            # Schema type coercion: a float that is integral for an integer
            # parameter must round-trip as int, otherwise canonical compare
            # (and some mocks) reject a valid 95.0 vs 95.
            typ = decl.get("type")
            if isinstance(typ, (list, tuple)):
                typ = typ[0] if typ else None
            if typ in ("integer", "int") and isinstance(value, float) and \
                    value.is_integer():
                value = int(value)
            if typ in ("number", "float") and isinstance(value, float) and \
                    value.is_integer() and not isinstance(value, bool):
                src = atext or next((t for t in job["texts"] if t), "")
                if src and "." not in src and "e" not in src.lower():
                    value = int(value)
            arg_maps[(b, ti, slot)][job["pname"]] = value

    results: list[list[dict[str, Any]]] = []
    for b, m in enumerate(meta):
        scored: list[tuple[float, int, dict[str, Any]]] = []
        order = 0
        for ti, fn in enumerate(m["tools"]):
            for slot in range(active.shape[2]):
                if float(active[b, ti, slot]) < eff_call_threshold:
                    break
                args = arg_maps.get((b, ti, slot), {})
                # Active already exceeded call_threshold; a no-argument call
                # is still a real call.  The old 0.9 gate silently dropped
                # no-arg tools (generate_random_fact, get_stock_info, ...).
                rank = float(active[b, ti, slot])
                if tool_logits is not None:
                    import os as _os
                    w = float(_os.environ.get("REBAR_MT_TOOL_RANK_W", "1"))
                    # The tool head is trained for tool selection; decode
                    # must use it.  Active tells *how many* slots a tool has,
                    # tool_logits tells *which* tool.
                    rank += w * float(tool_logits[b, ti])
                scored.append((rank, order,
                               {str(fn["name"]): args}))
                order += 1
        if counts is not None:
            k = int(counts[b])
            scored = sorted(scored, key=lambda x: (-x[0], x[1]))[:k]
            scored.sort(key=lambda x: x[1])
        results.append([c for _p, _o, c in scored])
    return results


class FunctionPlanner:
    """Runtime wrapper: frozen encoder + trained planner head for one request.

    Mirrors ``SchemaCallDecoder``'s lazy-loading shape so the BFCL harness can
    switch between them with an environment variable.  Encoder and checkpoint
    paths follow the same ``.cache``/``models`` layout, with environment
    overrides for runs outside the checkout.
    """

    def __init__(
        self,
        ckpt: str | Path | None = None,
        device: str | None = None,
        max_length: int = 512,
        call_threshold: float = 0.5,
        presence_threshold: float = 0.5,
    ) -> None:
        if ckpt is None:
            ckpt = os.environ.get(
                "REBAR_FUNCTION_PLANNER_CKPT",
                str(Path(__file__).resolve().parents[1] / "models"
                    / "function_planner" / "function_planner.pt"),
            )
        self.ckpt = str(ckpt)
        self.device = device
        self.max_length = int(max_length)
        self.call_threshold = float(call_threshold)
        self.presence_threshold = float(presence_threshold)
        self._tok = None
        self._encoder = None
        self._head = None
        self._torch = None
        self._value_completion = False
        self._span_gate = False
        self._action_decode = False

    def _ensure(self) -> None:
        if self._head is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        root = Path(__file__).resolve().parents[1]
        cache = Path(os.environ.get(
            "REBAR_MODERNBERT_CACHE", str(root / ".cache" / "modernbert-base")))
        enc_ckpt = Path(os.environ.get(
            "REBAR_MODERNBERT_CKPT",
            str(root / "models" / "modernbert_4head" / "modernbert_4head.pt")))
        self._tok = AutoTokenizer.from_pretrained(str(cache))
        encoder = AutoModel.from_pretrained(
            str(cache), attn_implementation="sdpa", use_kernels=False)
        if enc_ckpt.is_file():
            ck = torch.load(str(enc_ckpt), map_location="cpu",
                            weights_only=False)
            sd = (ck.get("model_state_dict", ck.get("state_dict", ck))
                  if isinstance(ck, dict) else ck)
            enc_sd = {k[len("encoder."):]: v for k, v in sd.items()
                      if k.startswith("encoder.")}
            encoder.load_state_dict(enc_sd, strict=False)
        self._encoder = encoder.to(dev).eval()
        for p in self._encoder.parameters():
            p.requires_grad = False
        ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
        # Optional fine-tuned encoder layers saved with the planner checkpoint.
        # Old checkpoints have no encoder_state and keep the frozen encoder.
        enc_state = ck.get("encoder_state") or {}
        if isinstance(enc_state, dict) and enc_state:
            prefixed = {k[len("encoder."):]: v for k, v in enc_state.items()
                        if k.startswith("encoder.")}
            encoder.load_state_dict(prefixed or enc_state, strict=False)
        # Checkpoints trained by a newer branch may carry config fields this
        # runtime does not know (e.g. the joint assignment head's label_dim).
        # Keep the known configuration and let load_head_state drop the
        # matching weights instead of failing the whole planner.
        raw_cfg = ck.get("config") or {}
        known = {f.name for f in fields(FunctionPlannerConfig)}
        cfg = FunctionPlannerConfig(**{k: v for k, v in raw_cfg.items()
                                       if k in known})
        state = ck["state_dict"]
        if any(k.startswith("planner.") for k in state):
            # A training checkpoint (MTControllerHead) nests the planner head
            # under ``planner.``.  Without stripping it, load_head_state sees
            # only unexpected keys and silently runs a random planner head
            # (observed 1/20 through production inference).  Accept both
            # formats so no caller can hit that path.
            state = {k[len("planner."):]: v for k, v in state.items()
                     if k.startswith("planner.")}
        if not any(k.startswith("span_emb.") for k in state):
            # Checkpoint from before the multi-span pointer: its config has no
            # max_spans, so the dataclass default would enable random heads.
            cfg.max_spans = 1
        self._head = FunctionPlannerHead(cfg).to(dev)
        missing, _unexpected, dropped = load_head_state(self._head, state)
        # A checkpoint trained before a head must not run it with random
        # weights.  A head whose vocabulary changed (the action decoder's
        # literal set) is dropped rather than loaded at shifted indices.
        self._value_completion = not any(
            k.startswith(("enum_head", "bool_head")) for k in missing)
        self._span_gate = not any(k.startswith("span_gate") for k in missing)
        self._action_decode = not any(
            k.startswith("action_") for k in list(missing) + dropped)
        self._mode_head = not any(k.startswith("mode_head")
                                  for k in list(missing) + dropped)
        self._count_head = not any(k.startswith("count_head")
                                   for k in list(missing) + dropped)
        self._head.eval()

    def generate(self, query: str, specs: Any) -> list[dict]:
        """Calls for one request, or [] when nothing clears the thresholds."""
        self._ensure()
        torch = self._torch
        ex = encode_planner_example(
            self._tok, query, specs, max_length=self.max_length,
            max_tools=self._head.cfg.max_tools,
            max_params=self._head.cfg.max_params)
        keys = ("input_ids", "attention_mask", "query_mask", "tool_mask",
                "param_token_mask", "param_type", "param_required")
        batch = {k: ex[k].unsqueeze(0).to(self.device) for k in keys}
        with torch.no_grad():
            hidden = self._encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).last_hidden_state
            out = self._head(
                enc_hidden=hidden,
                query_mask=batch["query_mask"],
                tool_mask=batch["tool_mask"],
                param_token_mask=batch["param_token_mask"],
                param_type=batch["param_type"],
                param_required=batch["param_required"],
            )
        if not self._count_head:
            out.pop("count_logits", None)
        calls = decode_planner_calls(
            out, [ex["meta"]], call_threshold=self.call_threshold,
            presence_threshold=self.presence_threshold,
            enum_threshold=0.5 if self._value_completion else 2.0,
            bool_threshold=0.5 if self._value_completion else 2.0,
            head=self._head if self._action_decode else None,
            use_gate=self._span_gate)
        return calls[0] if calls else []

    def plan(self, query: str, specs: Any) -> dict:
        """Return ``{"mode", "calls", "mode_logits"}`` for a state query.

        The mode head is new; older checkpoints without it get ``call`` when
        calls are emitted and ``direct`` otherwise, preserving fallback
        behaviour.  No free-form text is generated.
        """
        self._ensure()
        torch = self._torch
        ex = encode_planner_example(
            self._tok, query, specs, max_length=self.max_length,
            max_tools=self._head.cfg.max_tools,
            max_params=self._head.cfg.max_params)
        keys = ("input_ids", "attention_mask", "query_mask", "tool_mask",
                "param_token_mask", "param_type", "param_required")
        batch = {k: ex[k].unsqueeze(0).to(self.device) for k in keys}
        with torch.no_grad():
            hidden = self._encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            ).last_hidden_state
            out = self._head(
                enc_hidden=hidden,
                query_mask=batch["query_mask"],
                tool_mask=batch["tool_mask"],
                param_token_mask=batch["param_token_mask"],
                param_type=batch["param_type"],
                param_required=batch["param_required"],
            )
        if not self._count_head:
            out.pop("count_logits", None)
        calls = decode_planner_calls(
            out, [ex["meta"]], call_threshold=self.call_threshold,
            presence_threshold=self.presence_threshold,
            enum_threshold=0.5 if self._value_completion else 2.0,
            bool_threshold=0.5 if self._value_completion else 2.0,
            head=self._head if self._action_decode else None,
            use_gate=self._span_gate)
        calls = calls[0] if calls else []
        if self._mode_head:
            probs = torch.softmax(out["mode_logits"][0].float(), -1)
            mode_idx = int(probs.argmax())
            mode = MODE_LABELS[mode_idx]
            mode_prob = float(probs[mode_idx])
        else:
            mode = "call" if calls else "direct"
            mode_prob = 1.0
        return {"mode": mode, "mode_prob": mode_prob, "calls": calls}


def value_action_loss(
    action_logits: torch.Tensor,
    action_target: torch.Tensor | None,
    weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Teacher-forced CE over the generative value action sequence."""
    if action_target is None or not bool((action_target != -100).any()):
        zero = action_logits.new_zeros(())
        return {"action": zero, "loss": zero * weight}
    n_actions = action_logits.shape[-1]
    ce = F.cross_entropy(
        action_logits.reshape(-1, n_actions), action_target.reshape(-1),
        ignore_index=-100)
    return {"action": ce.detach(), "loss": ce * weight}
