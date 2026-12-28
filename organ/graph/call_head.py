"""Which tools a request calls, and with what: the trained call head inside code checks.

The head (e5 encoder, three weight-shared passes) scores each offered tool, and for each
argument points at the words of the request that give it. Code turns those words into the
schema's type, drops a call whose required argument is not said, and repeats a tool once per
part of a request that names it again. The head chooses; it never writes a value.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from organ.internal import goals

FOLDER = Path(__file__).resolve().parents[2] / "models_rust_new" / "call"
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_SEPARATOR = re.compile(r"\s*(?:,|;|\band\b|\by\b)\s*")


@lru_cache(maxsize=1)
def _model():
    from model.input_rust import RustInput
    return RustInput(FOLDER)


def _params(tool: dict) -> list[dict]:
    schema = tool.get("parameters") or {}
    required = set(schema.get("required") or [])
    return [{"name": n, "type": p.get("type", "str"), "description": p.get("description", ""),
             "optional": n not in required, "spec": p}
            for n, p in (schema.get("properties") or {}).items()]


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
            return False, None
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


_COORDINATED = re.compile(r"[,;]|\b(?:and|then|also|plus|or|as well as|y|luego)\b", re.I)
MAX_PER_TOOL = 8


def _shape(words: str) -> str:
    """Roughly what kind of thing a span is, so that a repeat only takes its like."""
    if _NUMBER.fullmatch(words.strip().split()[0] if words.split() else ""):
        return "number"
    return "name" if words[:1].isupper() else "word"


def _read(model, text: str, tool: dict, params: list[dict]):
    """For each parameter, (start, end, value) of the words that give it, or None."""
    questions = [f"which words give the {p['name'].replace('_', ' ')} ({p['type']}: "
                 f"{str(p['description'])[:100]}) for {tool['name']}?" for p in params]
    start, end, offsets, _ = model.spans(questions, [text] * len(params))
    out = []
    for k, param in enumerate(params):
        first = int(start[k].argmax())
        found = None
        if first:
            last = first + int(end[k][first:first + 30].argmax())
            a, b = offsets[k][first][0], offsets[k][last][1]
            fits, value = convert(text[a:b], param["spec"])
            if fits:
                found = (a, b, value)
        out.append(found)
    return out


def _complete(params: list[dict], found: list) -> bool:
    return all(f is not None or p["optional"] for p, f in zip(params, found))


def _arguments(params: list[dict], found: list) -> dict:
    return {p["name"]: f[2] for p, f in zip(params, found) if f is not None}


def _repeats(model, text: str, tool: dict, params: list[dict], found: list) -> list[dict]:
    """More calls of the same tool: blank out the words one argument used and ask again.

    Accepted only when the new words are another of the same kind, listed with the first
    ("for 4 and for 10 seconds"), and are not already another argument's value.
    """
    calls = [_arguments(params, found)]
    for k, param in enumerate(params):
        if found[k] is None or param["spec"].get("type") in ("boolean", "array"):   # nothing single said to vary
            continue
        masked, current, seen = text, found[k], [found[k]]
        while len(calls) < MAX_PER_TOOL:
            a, b = current[0], current[1]
            masked = masked[:a] + "_" * (b - a) + masked[b:]   # same length, same offsets
            new = _read(model, masked, tool, [param])[0]
            if new is None or "_" in masked[new[0]:new[1]] or any(new[2] == s[2] for s in seen):
                break
            if any(f is not None and new[0] < f[1] and f[0] < new[1] for f in found):
                break
            near = min(seen, key=lambda s: abs(s[0] - new[0]))
            between = text[min(near[1], new[1]):max(near[0], new[0])]
            if _shape(text[new[0]:new[1]]) != _shape(text[near[0]:near[1]]) or not _COORDINATED.search(between) or len(between.split()) > 3:
                break
            calls.append(_arguments(params, found) | {param["name"]: new[2]})
            seen.append(new)
            current = new
        if len(calls) > 1:
            break   # one argument varies; the others are shared
    return calls


def _calls_in(model, text: str, tools: list[dict]) -> list[tuple[str, dict]]:
    lines = [f"{t['name']}: {str(t.get('description', ''))[:200]}" for t in tools]
    chosen = [t for t, s in zip(tools, model.scores([text] * len(tools), lines)) if s > 0]
    out = []
    for tool in chosen:
        params = _params(tool)
        found = _read(model, text, tool, params) if params else []
        if not _complete(params, found):
            continue
        out += [(tool["name"], args) for args in _repeats(model, text, tool, params, found)]
    return out


def calls(request: str, tools: list[dict]) -> list[tuple[str, dict]]:
    """Every call the request asks for. `tools` carry standard schemas (tool_schema.standard)."""
    if not tools or not request.strip():
        return []
    model = _model()
    out = _calls_in(model, request, tools)
    parts = goals.split(request)
    if len(parts) > 1:   # the same tool asked for twice: one span per argument cannot say both
        needs = {t["name"]: (t.get("parameters") or {}).get("required") or [] for t in tools}
        for part in parts:
            for name, args in _calls_in(model, part, tools):
                again = [a for n, a in out if n == name]
                # a second call only when every required value differs from every earlier call's
                if again and needs[name] and all(args[k] != a.get(k) for a in again for k in needs[name]):
                    out.append((name, args))
    return out
