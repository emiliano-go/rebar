"""Input head: any phrasing -> a typed request (tool, action, values copied from the words).

The tools are not fixed classes: each (action, tool) is described in words from the registry and
the model ranks descriptions against the request, so a new tool needs no retraining. Values are
spans of the request picked by a start/end head; code never invents one.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from organ.internal import goals
from organ.internal.timex import read_when

ENCODER = "intfloat/e5-small-v2"
MODEL = Path(__file__).resolve().parents[2] / "models" / "understand" / "input.pt"
NONE = "none"
MAX_LEN = 160
UNSURE = 0.6  # below this the head asks instead of acting
CHANGES = ("create", "edit", "delete")  # these run only after the person says yes
_REFERENCE = re.compile(r"\b(it|that|that one|this one|the same|them|those)\b", re.IGNORECASE)
_VERBS = {"create": "add or save", "edit": "change or correct", "delete": "remove",
          "query": "look up or list", "total": "add up or count"}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fields: dict[str, str]   # field -> type
    actions: tuple[str, ...]


@dataclass
class Request:
    tool: str
    action: str
    values: dict[str, str] = field(default_factory=dict)
    sure: float = 0.0
    text: str = ""           # the words this request was read from
    when: dict[str, str] = field(default_factory=dict)  # date/time values as ISO, by code
    referred: str = ""       # the field filled from an earlier mention

    @property
    def ask(self) -> bool:
        return self.tool != NONE and self.sure < UNSURE

    @property
    def confirm(self) -> bool:
        return self.action in CHANGES


def from_registry(tools: Sequence[dict[str, Any]]) -> list[Tool]:
    out = []
    for t in tools:
        actions = tuple(t.get("actions") or ())
        fields = {k: str(v) for k, v in (t.get("fields") or {}).items()}
        if "money" in fields.values() or "number" in fields.values():
            actions += ("total",)
        out.append(Tool(t["name"], t.get("description") or "", fields, actions))
    return out


def tool_text(tool: Tool | None) -> str:
    if tool is None:
        return "nothing to do with the saved records: chat, a general question, or something else"
    return f"{tool.name}: {tool.description}"


def action_text(tool: Tool, action: str) -> str:
    return f"{_VERBS.get(action, action)} something in {tool.name}"


def slot_text(tool_name: str, name: str, kind: str) -> str:
    return f"which words give the {name.replace('_', ' ')} ({kind.split('@')[0]}) for {tool_name}?"


def _softmax(scores) -> np.ndarray:
    x = np.asarray(scores.detach() if hasattr(scores, "detach") else scores, dtype=np.float64)
    x = np.exp(x - x.max())
    return x / x.sum()


def understand(model, text: str, tools: Sequence[Tool],
               now: datetime | None = None) -> Request:
    """One request: which tool (or none), then which action, then the values."""
    options: list[Tool | None] = [None, *tools]
    probs = _softmax(model.scores([text] * len(options), [tool_text(t) for t in options]))
    best = int(probs.argmax())
    tool = options[best]
    if tool is None:
        return Request(NONE, "", sure=float(probs[best]), text=text)
    acts = _softmax(model.scores([text] * len(tool.actions),
                                 [action_text(tool, a) for a in tool.actions]))
    chosen = int(acts.argmax())
    out = Request(tool.name, tool.actions[chosen], sure=float(probs[best] * acts[chosen]),
                  text=text)
    names = list(tool.fields)
    if not names:
        return out
    start, end, offsets, _ = model.spans(
        [slot_text(tool.name, n, tool.fields[n]) for n in names], [text] * len(names))
    for i, name in enumerate(names):
        a = int(start[i].argmax())
        if a == 0:
            continue
        b = a + int(end[i][a:a + 12].argmax())
        out.values[name] = text[int(offsets[i][a][0]):int(offsets[i][b][1])]
    moment = now or datetime.now().astimezone()
    for name, value in out.values.items():
        kind = tool.fields[name]
        if kind not in ("date", "time"):
            continue
        read = read_when(value, moment)
        stamp = read.day if kind == "date" else read.start
        if stamp is not None and read.problem is None:
            out.when[name] = stamp.isoformat()
    return out


def resolve(request: Request, tool: Tool, recent: Sequence[tuple[str, str]]) -> Request:
    """Fill a missing item or title that was only pointed at ("delete it"), from the newest
    mention in this chat. `recent` holds (tool, value) pairs, oldest first."""
    main = next((n for n in ("title", "item") if n in tool.fields), "")
    said = request.values.get(main, "")
    pointed = _REFERENCE.fullmatch(said.strip()) or (not said and _REFERENCE.search(request.text))
    if not main or not pointed or request.action not in ("edit", "delete", "query"):
        return request
    for owner, value in reversed(recent):
        if owner == request.tool:
            request.values[main], request.referred = value, main
            return request
    request.values.pop(main, None)
    request.sure = 0.0  # it points at something this chat never named: ask
    return request


def understand_all(model, text: str, tools: Sequence[Tool],
                   recent: Sequence[tuple[str, str]] = (),
                   now: datetime | None = None) -> list[Request]:
    """Every request in a message, in order; each may point back at the ones before it."""
    by_name = {t.name: t for t in tools}
    seen = list(recent)
    out: list[Request] = []
    for part in goals.split(text):
        got = understand(model, part, tools, now)
        if got.tool != NONE:
            got = resolve(got, by_name[got.tool], seen)
            main = got.values.get("title") or got.values.get("item")
            if main:
                seen.append((got.tool, main))
        out.append(got)
    real = [r for r in out if r.tool != NONE]
    return real or out[:1]
