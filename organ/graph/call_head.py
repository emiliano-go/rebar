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


MAX_PER_TOOL = 8


def _read(model, text: str, tool: dict, params: list[dict], k: int = 1):
    """For each parameter, (value, span, score) the words give for the k-th call, or None.

    ``span`` is the character range of the words; ``score`` is the head's start logit there.
    """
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
            span = (offsets[i][first][0], offsets[i][last][1])
            fits, value = convert(text[span[0]:span[1]], param["spec"])
            if fits:
                found = (value, span, float(start[i][first]))
        out.append(found)
    return out


def _arguments(params: list[dict], found: list) -> dict:
    return {p["name"]: f[0] for p, f in zip(params, found) if f is not None}


def _calls_of(model, text: str, tool: dict, known=None, lacks: list | None = None) -> list[dict]:
    """Every call of one tool: ask for call 1, then 2, ... until the request gives nothing new.

    A later call keeps the first call's values for whatever it does not say itself. It counts only
    when it says some value in words that differ from the previous call's words for that parameter.
    """
    params = _params(tool)
    if not params:
        return [{}]
    found = _read(model, text, tool, params)
    if known is not None:       # what the message leaves out and the chat holds
        found = [f if f is not None or p["optional"] else known(tool, p) for p, f in zip(params, found)]
    open_ = [p["name"] for p, f in zip(params, found) if f is None and not p["optional"]]
    if open_:
        if lacks is not None:
            lacks.append((tool["name"], open_))
        return []
    calls, spans = [_arguments(params, found)], [[f and f[1] for f in found]]
    for k in range(2, MAX_PER_TOOL + 1):
        again_found = _read(model, text, tool, params, k)
        said = _arguments(params, again_found)
        if not said:
            break
        taken = {p["name"]: spans[-1][i] for i, p in enumerate(params)}
        fresh = any(f is not None and f[1] != taken[p["name"]] for p, f in zip(params, again_found))
        if not fresh:
            break
        merged = dict(calls[0])
        merged.update(said)
        if merged in calls:
            break
        calls.append(merged)
        spans.append([f[1] if f is not None else None for f in again_found])
    return calls


def _calls_in(model, text: str, tools: list[dict], known=None, lacks: list | None = None) -> list[tuple[str, dict]]:
    lines = [f"{t['name']}: {str(t.get('description', ''))[:200]}" for t in tools]
    scored = [(s, t) for t, s in zip(tools, model.scores([text] * len(tools), lines)) if s > 0]
    if known is not None and scored:
        # what the chat holds serves the tool this message asks for most; any other has to be
        # asked for in words of its own
        best = max(scored, key=lambda x: x[0])[1]
        return [(t["name"], args) for _, t in scored
                for args in _calls_of(model, text, t, known if t is best else None, lacks)]
    chosen = [t for _, t in scored]
    return [(t["name"], args) for t in chosen for args in _calls_of(model, text, t, known)]


def calls(request: str, tools: list[dict], graph: Any = None, origins: dict | None = None,
          lacks: list | None = None) -> list[tuple[str, dict]]:
    """Every call the request asks for. `tools` carry standard schemas (tool_schema.standard).
    `graph`: the chat so far (chat_graph). A required argument the request does not say is taken
    from there; `origins` then tells which node each came from, `lacks` which
    tools were asked for and are not called, with what nobody has said."""
    if not tools or not request.strip():
        return []
    model = _model()
    if graph is None:
        return _calls_in(model, request, tools)
    from organ.graph import chat_graph
    values = chat_graph.held(graph)

    def known(tool: dict, param: dict):
        got = chat_graph.supply(values, lambda v: convert(str(v), param["spec"]) if not isinstance(v, bool) else (param["spec"].get("type") == "boolean", v),
                                lambda h: chat_graph.names(h, param["name"], tool["name"]))
        if got is None:
            return None
        if origins is not None:
            origins["%s.%s" % (tool["name"], param["name"])] = got[1]
        return got[0], None, 0.0
    return _calls_in(model, request, tools, known, lacks)
