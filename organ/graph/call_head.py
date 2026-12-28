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


def _calls_in(model, text: str, tools: list[dict]) -> list[tuple[str, dict]]:
    lines = [f"{t['name']}: {str(t.get('description', ''))[:200]}" for t in tools]
    chosen = [t for t, s in zip(tools, model.scores([text] * len(tools), lines)) if s > 0]
    out = []
    for tool in chosen:
        params = _params(tool)
        args, complete = {}, True
        if params:
            questions = [f"which words give the {p['name'].replace('_', ' ')} ({p['type']}: "
                         f"{str(p['description'])[:100]}) for {tool['name']}?" for p in params]
            start, end, offsets, _ = model.spans(questions, [text] * len(params))
            for k, param in enumerate(params):
                first = int(start[k].argmax())
                fits = False
                if first:
                    last = first + int(end[k][first:first + 30].argmax())
                    words = text[offsets[k][first][0]:offsets[k][last][1]]
                    fits, value = convert(words, param["spec"])
                    if fits:
                        args[param["name"]] = value
                if not fits and not param["optional"]:
                    complete = False
        if complete:
            out.append((tool["name"], args))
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
