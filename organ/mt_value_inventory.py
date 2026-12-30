"""Typed query values and occurrence-aware argument resolution.

The inventory is deliberately generic: quoted spans, file/path tokens,
numbers, enum members, and proper-noun phrases, each with its query
position and source.  Repeated calls to the same tool consume successive
values for the same parameter instead of copying the first value.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import re
from dataclasses import dataclass
from typing import Any

from organ.mt_arg_bind import bind_args


@dataclass
class QueryValue:
    value: Any
    kind: str
    source: str
    position: int


_STOP_CAPS = {
    "What", "Which", "Where", "When", "Who", "How", "Please", "Find", "Show",
    "List", "Read", "Write", "Create", "Delete", "Move", "Copy", "Search",
    "Get", "Set", "Can", "Could", "Would", "I", "The", "A", "An", "It",
    "This", "That", "First", "Then", "Also", "User", "Task", "State",
}


def _add(out, value, kind, source, pos):
    if value is None or value == "":
        return
    out.append(QueryValue(value, kind, source, pos))


def query_values(text):
    text = str(text or "")
    out = []
    for m in re.finditer(r"['\"]([^'\"]{1,160})['\"]", text):
        _add(out, m.group(1), "string", "quoted", m.start())
    for m in re.finditer(r"(?<![\w/])((?:[./~]?[\w.-]+/)*[\w.-]+\.[A-Za-z0-9]+)", text):
        _add(out, m.group(1), "file", "file", m.start())
    for m in re.finditer(r"-?\d+(?:\.\d+)?", text):
        raw = m.group(0)
        try:
            v = float(raw) if "." in raw else int(raw)
        except Exception:
            _fell_back()
            v = raw
        _add(out, v, "number", "number", m.start())
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", text):
        v = m.group(1)
        if v not in _STOP_CAPS and not any(
                w in _STOP_CAPS for w in v.split()[:1]):
            _add(out, v, "string", "proper_noun", m.start())
    # de-duplicate by (value, position)
    seen = set(); uniq = []
    for x in sorted(out, key=lambda z: z.position):
        key = (str(x.value), x.position)
        if key in seen:
            continue
        seen.add(key); uniq.append(x)
    return uniq


def _candidates(param, decl, text, values):
    typ = decl.get("type")
    if isinstance(typ, (list, tuple)):
        typ = typ[0] if typ else "string"
    enum = decl.get("enum") or []
    low = str(text or "").lower()
    if isinstance(enum, list) and enum:
        vals = []
        for e in enum:
            pos = low.find(str(e).lower())
            if pos >= 0:
                vals.append((pos, e))
        return [e for _, e in sorted(vals)]
    if typ in ("integer", "int", "number", "float", "double"):
        return [v.value for v in values if v.kind == "number" and
                not isinstance(v.value, str)]
    if typ in ("boolean", "bool"):
        return []
    pl = str(param or "").lower()
    if "path" in pl or "folder" in pl or "dir" in pl or "directory" in pl:
        return [v.value for v in values if v.kind == "file"] + \
               [q for q in re.findall(r"(?:^|\s)((?:/|\./|~/)[\w./-]+)", text)]
    if "file" in pl or "name" in pl or "city" in pl or "origin" in pl or \
            "destination" in pl or "stock" in pl or "symbol" in pl:
        fs = [v.value for v in values if v.kind == "file"]
        if fs:
            return fs
    return [v.value for v in values if v.kind == "string"]


def resolve_calls_args(methods, text, deps=None):
    """Bind each call; repeated tools consume successive parameter values."""
    text = str(text or "")
    values = query_values(text)
    occurrences = {}
    out = []
    for i, method in enumerate(methods):
        props = dict(getattr(method, "properties", {}) or {})
        name = str(getattr(method, "name", "") or "")
        occ = occurrences.get(name, 0)
        occurrences[name] = occ + 1
        try:
            args = bind_args(method, text, {})
        except Exception:
            _fell_back()
            args = {}
        for param, decl in props.items():
            if not isinstance(decl, dict):
                decl = {}
            cand = _candidates(param, decl, text, values)
            if not cand:
                continue
            cur = args.get(param)
            # Missing or duplicated value on a repeated call: take the
            # occurrence-th value for this parameter.
            if cur in (None, "", [], {}) or (
                    occ > 0 and cur == cand[0] and len(cand) > 1):
                idx = min(occ, len(cand) - 1)
                args[param] = cand[idx]
        out.append(args)
    return out
