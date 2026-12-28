"""Which tools a request calls, and with what: the trained call head inside code checks.

The head (e5 encoder, three weight-shared passes) scores each offered tool, and for each
argument points at the words of the request that give it. Code turns those words into the
schema's type, drops a call whose required argument is not said, and asks again for a second and
later call of the same tool until there is none. The head chooses; it never writes a value.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

FOLDER = Path(__file__).resolve().parents[2] / "models_rust_new" / "call"
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_SEPARATOR = re.compile(r"\s*(?:,|;|\band\b|\by\b)\s*")


@lru_cache(maxsize=1)
def _model():
    from model.input_rust import RustInput
    return RustInput(FOLDER)


_TRAINED = {"string": "str", "integer": "int", "number": "float", "boolean": "bool", "object": "Dict"}


def _trained_name(spec: dict) -> str:
    """The type name as the head saw it in training (its data writes Python names)."""
    kind = spec.get("type", "string")
    if kind == "array":
        item = (spec.get("items") or {}).get("type")
        return f"List[{_TRAINED[item]}]" if item in _TRAINED else "List"
    return _TRAINED.get(kind, "str")


def _params(tool: dict) -> list[dict]:
    schema = tool.get("parameters") or {}
    required = set(schema.get("required") or [])
    return [{"name": n, "type": _trained_name(p), "description": p.get("description", ""),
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


MAX_PER_TOOL = 8


def _read(model, text: str, tool: dict, params: list[dict], k: int = 1):
    """For each parameter, the value the words give for the k-th call of the tool, or None."""
    nth = f"for call {k}, " if k > 1 else ""
    questions = [nth + f"which words give the {p['name'].replace('_', ' ')} ({p['type']}: "
                 f"{str(p['description'])[:100]}) for {tool['name']}?" for p in params]
    start, end, offsets, _ = model.spans(questions, [text] * len(params))
    out = []
    for i, param in enumerate(params):
        first = int(start[i].argmax())
        found = None
        if first:
            last = first + int(end[i][first:first + 30].argmax())
            fits, value = convert(text[offsets[i][first][0]:offsets[i][last][1]], param["spec"])
            if fits:
                found = (value,)
        out.append(found)
    return out


def _arguments(params: list[dict], found: list) -> dict:
    return {p["name"]: f[0] for p, f in zip(params, found) if f is not None}


def _calls_of(model, text: str, tool: dict) -> list[dict]:
    """Every call of one tool: ask for call 1, then 2, ... until the request gives nothing new.

    A later call keeps the first call's values for whatever it does not say itself.
    """
    params = _params(tool)
    if not params:
        return [{}]
    found = _read(model, text, tool, params)
    if not all(f is not None or p["optional"] for p, f in zip(params, found)):
        return []
    calls = [_arguments(params, found)]
    for k in range(2, MAX_PER_TOOL + 1):
        said = _arguments(params, _read(model, text, tool, params, k))
        again = calls[0] | said
        if not said or again in calls:
            break
        calls.append(again)
    return calls


def _calls_in(model, text: str, tools: list[dict]) -> list[tuple[str, dict]]:
    lines = [f"{t['name']}: {str(t.get('description', ''))[:200]}" for t in tools]
    chosen = [t for t, s in zip(tools, model.scores([text] * len(tools), lines)) if s > 0]
    return [(t["name"], args) for t in chosen for args in _calls_of(model, text, t)]


def calls(request: str, tools: list[dict]) -> list[tuple[str, dict]]:
    """Every call the request asks for. `tools` carry standard schemas (tool_schema.standard)."""
    if not tools or not request.strip():
        return []
    model = _model()
    return _calls_in(model, request, tools)
