"""Chats with tools from open sets, as training.step.rows takes them: xLAM's single requests, and the
real multi-turn chats of ToolACE and Glaive (Apache-2.0; the exam's are Glaive's, whose tools answer). Tools of a benchmark are left out by name, and every
chat that shares nine words in a row with one, in a message or a tool."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from organ.graph.tool_schema import standard
from training.decision import toolace
from training.eval_guard import copied
from training.step.rows import Did, Turn

XLAM = Path("/data/agent-work/understand/call3")


@lru_cache(maxsize=1)
def barred() -> frozenset[str]:
    from training.eval_guard import bfcl_eval_function_names
    return frozenset(str(n).split(".")[-1].lower() for n in bfcl_eval_function_names())


def clean(tools: list[dict]) -> bool:
    return not any(t["name"].split(".")[-1].lower() in barred() for t in tools) and not copied(*(d for t in tools for d in _told(t)))


def _told(node: object) -> Iterator[str]:
    """Every description in a tool."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "description" and isinstance(value, str):
                yield value
            else:
                yield from _told(value)


_TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "Dict": "object"}


def _tool(card: dict) -> dict:
    props = {}
    for p in card["params"]:
        kind = p["type"]
        spec = {"type": "array", "items": {"type": _TYPES.get(kind[5:-1], "string")}} if kind.startswith("List") else {"type": _TYPES.get(kind, "string")}
        props[p["name"]] = {**spec, "description": p["description"]}
    return {"name": card["name"], "description": card["description"],
            "parameters": {"type": "object", "properties": props, "required": [p["name"] for p in card["params"] if not p["optional"]]}}


def single(file: str) -> Iterator[tuple[list[dict], list[Turn]]]:
    """One request, its calls given out together in the order the request says them."""
    from organ.graph.words_value import convert
    with (XLAM / file).open() as fh:
        for line in fh:
            row = json.loads(line)
            tools = [_tool(t) for t in row["tools"]]
            if not tools or len(row["text"]) > 550 or copied(row["text"]) or not clean(tools):
                continue
            by = {t["name"]: t for t in tools}
            made: dict[tuple, dict] = {}
            for name, param, start, end, *k in row["values"]:
                made.setdefault((name, *(k or [1])), {})[param] = (start, end)
            # a call nothing is said for is none, unless it is the tool's only one
            made = {k: v for k, v in made.items() if any(s[0] >= 0 for s in v.values())}
            made.update({(name, 1): {} for name in row["called"] if not any(k[0] == name for k in made)})
            steps, good = [], " ".join(row["text"].split()) == row["text"]
            for (name, _k), spans in made.items():
                if name not in by:
                    good = False
                    break
                args, props = {}, by[name]["parameters"]["properties"]
                for param, (start, end) in spans.items():
                    if start >= 0 and param in props:
                        fits, value = convert(row["text"][start:end], props[param])
                        good = good and fits
                        args[param] = value
                held = {p: s for p, s in spans.items() if s[0] >= 0}
                steps.append((min((s[0] for s in held.values()), default=0), Did(name, args, None, spans=held)))
            if good:
                yield tools, [Turn(row["text"], [d for _, d in sorted(steps, key=lambda x: x[0])])]


def chats(held: bool, glaive: int = 0) -> Iterator[tuple[list[dict], list[Turn]]]:
    """Real chats: what each step brought is on the graph before the next one."""
    found = toolace.glaive(5, glaive or 4000) if glaive or held else toolace.conversations(False)
    for raw, messages in found:
        tools = [{**t, "parameters": standard(t["parameters"])} for t in raw]
        if not tools or not clean(tools) or any(" " in t["name"].strip() and len(t["name"]) > 60 for t in tools):
            continue
        if (glaive or held) and held != any(hashlib.sha1(t["name"].encode()).digest()[0] < 26 for t in tools):
            continue        # a tenth of the tools is the exam's; no chat with one of them is trained on
        names, turns, good = {t["name"] for t in tools}, [], True
        for m in messages:
            who, text = m["from"], m["value"]
            if who == "user":
                if text.lstrip().startswith("Role definition") or len(text) > 550:
                    break
                if copied(text):
                    break
                turns.append(Turn(" ".join(text.split()), []))
            elif not turns:
                break
            elif who == "assistant":
                calls = toolace._calls(text, names)
                if calls:
                    turns[-1].steps += [Did(n, a) for n, a in calls]
                elif text.lstrip().startswith("["):
                    turns.pop()         # a call that cannot be read teaches nothing
                    break
                elif not turns[-1].steps and text.rstrip().endswith("?"):
                    turns.pop()         # it asked back: for which tool is not on record
                    break
            elif who == "tool":
                open_ = [d for d in turns[-1].steps if d.back is None]
                for did, back in zip(open_, toolace._reply(text)):
                    did.back = back
                    did.failed = isinstance(back, dict) and bool(back.get("error"))
        if good and turns:
            yield tools, turns
