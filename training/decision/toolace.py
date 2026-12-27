"""Real tool descriptions and multi-turn calls from Team-ACE/ToolACE (Apache-2.0).

Turns each conversation into the same ranking samples the synthetic world produces.
The last HELD conversations are never trained on and measure real-world choice.
"""
from __future__ import annotations

import ast
import json
import random
import re
from typing import Any

from organ.internal.goals import split
from organ.internal.next_step import (FINISH, Done, State, Value, fits, tool_text,
                                      value_candidates, value_text)

PATH = "/data/agent-work/toolace/data.json"
HELD = 600


def _tools(system: str) -> list[dict[str, Any]]:
    start = system.find('[{"name"')
    if start < 0:
        return []
    try:
        tools, _ = json.JSONDecoder().raw_decode(system[start:])
    except ValueError:
        return []
    out = []
    for tool in tools:
        schema = tool.get("parameters") or {}
        required = schema.get("required") or tool.get("required") or []
        out.append({"name": tool["name"], "description": tool.get("description") or "",
                    "parameters": {"type": "object", "properties": schema.get("properties") or {},
                                   "required": [r for r in required if isinstance(r, str)]}})
    return out


def _calls(text: str, names: set[str]) -> list[tuple[str, dict[str, Any]]]:
    """'[Name A(x=1), b(y="(")]' -> [(name, args)]. Unreadable calls give an empty list."""
    text = text.strip()
    if not (text.startswith("[") and text.endswith(")]")):
        return []
    out, i = [], 1
    while i < len(text) - 1:
        name = next((n for n in sorted(names, key=len, reverse=True)
                     if text.startswith(n + "(", i)), None)
        if name is None:
            return []
        j, depth, quote = i + len(name), 0, ""
        while j < len(text):
            c = text[j]
            if quote:
                if c == "\\":
                    j += 1
                elif c == quote:
                    quote = ""
            elif c in "\"'":
                quote = c
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        body = text[i + len(name):j + 1]
        try:
            node = ast.parse("f" + body, mode="eval").body
            args = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        except (SyntaxError, ValueError, TypeError):
            return []
        out.append((name, args))
        i = j + 1
        while i < len(text) - 1 and text[i] in ", ":
            i += 1
    return out


def _reply(text: str) -> list[Any]:
    try:
        data = json.loads(text)
    except ValueError:
        return [text[:300]]
    if isinstance(data, list):
        return [d.get("results", d) if isinstance(d, dict) else d for d in data]
    return [data]


def conversations(held: bool) -> list[tuple[list[dict[str, Any]], list[dict[str, str]]]]:
    with open(PATH) as fh:
        data = json.load(fh)
    rows = data[-HELD:] if held else data[:-HELD]
    return [(t, row["conversations"]) for row in rows if (t := _tools(row["system"]))]


def samples(seed: int, count: int, held: bool = False, others: int = 10
            ) -> list[tuple[str, list[str], list[int], str]]:
    rng = random.Random(seed)
    convs = conversations(held)
    rng.shuffle(convs)
    pool = [t for tools, _ in convs[:2000] for t in tools]
    out: list[tuple[str, list[str], list[int], str]] = []

    def tool_sample(state: State, tools: list[dict[str, Any]], wanted: set[str]) -> None:
        offered = tools + [{"name": FINISH}]
        keep = [t for t in offered if t["name"] in wanted]
        rest = [t for t in tools if t["name"] not in wanted]
        rest += [t for t in rng.sample(pool, 6) if t["name"] not in {x["name"] for x in tools}]
        cands = keep + rng.sample(rest, min(len(rest), others - len(keep)))
        if FINISH not in wanted:
            cands.append({"name": FINISH})
        rng.shuffle(cands)
        out.append((state.text(), [tool_text(t, state) for t in cands],
                    [i for i, t in enumerate(cands) if t["name"] in wanted], "tool"))

    for tools, turns in convs:
        if len(out) >= count:
            break
        names = {t["name"] for t in tools}
        by_name = {t["name"]: t for t in tools}
        state = State()
        pending: list[tuple[str, dict[str, Any]]] = []
        for message in turns:
            who, text = message["from"], message["value"]
            if who == "user":
                if text.lstrip().startswith("Role definition"):
                    break  # a wrapper prompt, not something a person types
                state.requests.append(text[:600])
                parts = split(state.requests[-1])
                state.focus = parts[0] if len(parts) == 1 else state.requests[-1][:200]
                state.turn_start = len(state.done)
            elif not state.requests:
                break
            elif who == "assistant":
                calls = _calls(text, names)
                if not calls:
                    if text.lstrip().startswith("["):
                        break  # a call that could not be read: stop rather than teach "finish"
                    tool_sample(state, tools, {FINISH})
                    continue
                for name, args in calls:
                    tool_sample(state, tools, {n for n, _ in calls[len(pending):]} or {name})
                    tool = by_name[name]
                    taken: list[Any] = []
                    for param, value in args.items():
                        spec = tool["parameters"]["properties"].get(param) or {}
                        if param not in tool["parameters"]["required"]:
                            continue
                        options = [c for c in value_candidates(state) if fits(c.value, spec)[0]]
                        if spec.get("enum"):
                            options = [Value(v, "allowed values") for v in spec["enum"]]
                        right = [c for c in options if str(c.value).lower() == str(value).lower()]
                        if not right:
                            continue
                        wrong = [c for c in options if str(c.value).lower() != str(value).lower()]
                        pick = right[:1] + rng.sample(wrong, min(len(wrong), 9))
                        rng.shuffle(pick)
                        out.append((state.text(), [value_text(tool, param, c) for c in pick],
                                    [pick.index(right[0])], "value"))
                        taken.append(value)
                    pending.append((name, args))
            elif who == "tool":
                for (name, args), result in zip(pending, _reply(text)):
                    state.done.append(Done(name, args, result,
                                           isinstance(result, dict) and "error" in result))
                pending = []
    return out[:count]
