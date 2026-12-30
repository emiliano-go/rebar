"""Which tools a request calls, and with what: the trained call head inside code checks.

The head (e5 encoder, three weight-shared passes) scores each offered tool, and for each
argument points at the words of the request that give it. Code turns those words into the
schema's type, drops a call whose required argument is not said, and asks again for a second and
later call of the same tool until there is none. The head chooses; it never writes a value.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from organ.graph.words_value import convert

FOLDER = Path(__file__).resolve().parents[2] / "models_rust_new" / "call"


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
