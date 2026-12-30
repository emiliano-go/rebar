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
from organ.internal.timex import Period, read_period, read_when

ENCODER = "intfloat/e5-small-v2"
MODEL = Path(__file__).resolve().parents[2] / "models" / "understand" / "input.pt"
NONE = "none"
MAX_LEN = 160
STEM = 5           # letters a word must share with a store's name to stand for it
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
    until: dict[str, str] = field(default_factory=dict)  # the last day, when a period was asked about
    choices: dict[str, tuple[str, ...]] = field(default_factory=dict)  # what an unclear time can mean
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


def _names_store(text: str, tool: Tool) -> bool:
    """Does a word of the message share its stem with the store's own name ("remind me")?"""
    name = tool.name.rstrip("s")
    return any(len(w) >= STEM and (name.startswith(w.rstrip("s")) or w.startswith(name) and len(name) >= STEM)
               for w in re.findall(r"[a-z]+", text.lower()))


def _action(model, text: str, tool: Tool, actions: Sequence[str] | None) -> tuple[str, float]:
    offered = [a for a in tool.actions if actions is None or a in actions]
    if not offered:
        return "", 0.0
    chances = _softmax(model.scores([text] * len(offered), [action_text(tool, a) for a in offered]))
    return offered[int(chances.argmax())], float(chances.max())


def _choose(model, text: str, tools: Sequence[Tool], actions: Sequence[str] | None, holds) -> tuple[Tool | None, str, float]:
    """(tool, action, how sure). With `actions` the message is known to be about the records, so
    "none of them" is not an option. `holds(tool)`: does it hold a record the message names? What
    is looked up, changed or removed is where such a record is, when there is one."""
    options: list[Tool | None] = [*([None] if actions is None else []), *tools]
    chances = _softmax(model.scores([text] * len(options), [tool_text(t) for t in options]))
    best = int(chances.argmax())
    if options[best] is None:
        return None, "", float(chances[best])
    if actions is not None:
        named = [i for i, t in enumerate(options) if _names_store(text, t)]
        if named and best not in named:
            best = max(named, key=lambda i: chances[i])
            chances = np.where(np.isin(np.arange(len(options)), named), chances, 0.0)
            chances = chances / chances.sum()
    action, sure = _action(model, text, options[best], actions)
    if holds and action != "create" and not holds(options[best]):
        having = [i for i, t in enumerate(options) if holds(t)]
        if having:
            total = sum(float(chances[i]) for i in having)
            best = max(having, key=lambda i: chances[i])
            action, sure = _action(model, text, options[best], actions)
            return options[best], action, sure * float(chances[best]) / total
    return options[best], action, sure * float(chances[best])


def understand(model, text: str, tools: Sequence[Tool], now: datetime | None = None,
               actions: Sequence[str] | None = None, holds=None) -> Request:
    """One request: which tool (or none), then which action, then the values."""
    tool, action, sure = _choose(model, text, tools, actions, holds)
    if tool is None:
        return Request(NONE, "", sure=sure, text=text)
    out = Request(tool.name, action, sure=sure, text=text)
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
    _read_times(out, tool, moment)
    return out


def _read_times(out: Request, tool: Tool, moment: datetime) -> None:
    """The dates and times of a request, read by code. Its own words first, then with the word
    before them ("in" 2 hours); something new also takes what the whole message says."""
    whole = read_when(out.text, moment) if out.action == "create" else None
    for name, kind in tool.fields.items():
        if kind not in ("date", "time"):
            continue
        value = out.values.get(name, "").strip()
        if not value:
            stamp = whole and not whole.problem and (whole.start if kind == "time" else whole.day_stated and whole.day)
            if stamp and name in ("date", "due", "time"):
                out.when[name] = out.values[name] = stamp.isoformat()
            continue
        if kind == "time" and value.isdigit():
            value = "at " + value       # a bare hour in a time slot is one
        before = re.search(r"(\w+)\s+" + re.escape(value), out.text)
        for words in (value, before and before.group(0), "in " + value):     # "for 10 minutes"
            read = read_when(words, moment) if words else None
            stamp = read and (read.day if kind == "date" else read.start)
            if stamp and read.problem is None:
                out.when[name] = stamp.isoformat()
                break
            if read and read.problem and read.problem.candidates:
                out.choices[name] = read.problem.candidates
        if name not in out.when and kind == "date" and out.action in ("query", "total"):
            period = read_period(value, moment)
            if isinstance(period, Period):
                out.when[name] = period.start.isoformat()
                out.until[name] = period.end.isoformat()
    if whole and whole.repeat:
        slot = next((n for n, k in tool.fields.items() if k == "value@repeat"), "")
        if slot:
            out.values[slot] = out.values.get(slot) or whole.repeat
        else:
            out.sure = 0.0      # it repeats and this store cannot hold that: not to be half saved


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
                   now: datetime | None = None, actions: Sequence[str] | None = None,
                   holds=None) -> list[Request]:
    """Every request in a message, in order; each may point back at the ones before it."""
    by_name = {t.name: t for t in tools}
    seen = list(recent)
    out: list[Request] = []
    for part in goals.split(text):
        got = understand(model, part, tools, now, actions, holds and (lambda tool, part=part: holds(tool, part)))
        if got.tool != NONE:
            got = resolve(got, by_name[got.tool], seen)
            main = got.values.get("title") or got.values.get("item")
            if main:
                seen.append((got.tool, main))
        out.append(got)
    real = [r for r in out if r.tool != NONE]
    return real or out[:1]
