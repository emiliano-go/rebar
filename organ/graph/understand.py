"""Input head: any phrasing -> a typed request (tool, action, values copied from the words).

The tools are not fixed classes: each (action, tool) is described in words from the registry and
the model ranks descriptions against the request, so a new tool needs no retraining. Values are
spans of the request picked by a start/end head; code never invents one.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from calendar import monthrange
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from core_py.shared_words import _vocabulary
from organ.graph import leftover, reading
from organ.internal import goals
from organ.internal.timex import Period, read_period, read_when

ENCODER = "intfloat/e5-small-v2"
MODEL = Path(__file__).resolve().parents[2] / "models" / "understand" / "input.pt"
NONE = "none"
MAX_LEN = 160
STEM = 5           # letters a word must share with a store's name to stand for it
UNSURE = 0.6  # below this the head asks instead of acting
PLAINLY = 0.9            # as sure as this that something is new: that it is there already does not make it a change
RIVALS = 4         # stores compared when the likeliest cannot hold what was said
SLIM = 0.03        # below this chance a store is not a rival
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
    listed: bool = False     # a list of single things: "milk, eggs" is two of them
    happened: bool = False   # its records are of what took place: "the 20th" is the last one
    per: str = ""            # its amounts repeat: "month"
    planned: bool = False    # its records have a day of their own ahead: together they are the calendar
    words: tuple[str, ...] = ()     # what people call its records: "trip"
    vocabulary: tuple[str, ...] = ()    # every word the store says it knows
    outbound: bool = False   # meant for somebody else: never written without a yes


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
    lost: bool = False       # something stated fits no store: whoever saves this would be guessing
    referred: str = ""       # the field filled from an earlier mention
    also: str = ""           # what was said that the store has no field for, word for word

    @property
    def ask(self) -> bool:
        return self.tool != NONE and self.sure < UNSURE

    @property
    def confirm(self) -> bool:
        return self.action in CHANGES


def _own_words(spec: dict[str, Any]) -> tuple[str, ...]:
    """What a store calls itself and its kind of entry. Not the things it knows of ("flour"): said, one
    of those is content."""
    general = {k: v for k, v in spec.items() if k != "nouns"} | {"nouns": (spec.get("nouns") or {}).get("generic")}
    return tuple(sorted(_vocabulary(general) | {str(spec.get("per") or "")} - {""}))


def from_registry(tools: Sequence[dict[str, Any]]) -> list[Tool]:
    out = []
    for t in tools:
        actions = tuple(t.get("actions") or ())
        fields = {k: str(v) for k, v in (t.get("fields") or {}).items()}
        if "money" in fields.values() or "number" in fields.values():
            actions += ("total",)
        out.append(Tool(t["name"], t.get("description") or "", fields, actions, bool(t.get("on_hand")), bool(t.get("happened")), str(t.get("per") or ""),
                        bool(t.get("planned")), tuple(t.get("strong_keywords") or ()), _own_words(t), bool(t.get("outbound"))))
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


def main_field(tool: Tool) -> str:
    return next((n for n in ("title", "item") if n in tool.fields), "")


def _stores(model, text: str, tools: Sequence[Tool], held: Sequence[bool]) -> np.ndarray:
    """How likely each store is, for a message known to be about the records. A store the message
    names is the only candidate; so is one that holds a record the message names, if any does."""
    chances = _softmax(model.scores([text] * len(tools), [tool_text(t) for t in tools]))
    for only in (np.array([_names_store(text, t) for t in tools]), np.array(held)):
        if only.any():
            chances = np.where(only, np.maximum(chances, 1e-9), 0.0)
            chances = chances / chances.sum()
    return chances


def _spans(model, text: str, tool: Tool) -> dict[str, str]:
    """The words of the message for each field, as the head marks them."""
    names = list(tool.fields)
    if not names:
        return {}
    start, end, offsets, _ = model.spans(
        [slot_text(tool.name, n, tool.fields[n]) for n in names], [text] * len(names))
    base = {n: k.split("@")[0] for n, k in tool.fields.items()}
    out, taken = {}, {}

    def mark(i: int, name: str, barred=(0, 0)) -> None:
        begin = np.array(start[i], dtype=np.float64)
        begin[[j for j, (x, y) in enumerate(offsets[i][:len(begin)]) if j and x < barred[1] and y > barred[0]]] = -np.inf
        if a := int(begin.argmax()):
            b = a + int(end[i][a:a + 12].argmax())
            taken[name] = (int(offsets[i][a][0]), int(offsets[i][b][1]))
            out[name] = text[slice(*taken[name])]
    for i, name in enumerate(names):
        mark(i, name)
    main = main_field(tool)
    whose = next((n for n in out if base[n] == "person" and n != main and out[n] == out.get(main)), "")
    if whose:       # "dinner with sam": who it is with is not also what it is
        mark(names.index(main), main, taken[whose])     # nothing else to call it: the name stays
    typed = {v for n, v in out.items() if base[n] in ("money", "number", "date", "time")}
    # the words of an amount or a day are not also a category or a note
    return {n: v for n, v in out.items()
            if (v not in typed or base[n] in ("money", "number", "date", "time")) and _fits(v, tool.fields[n], text)}


def _fits(value: str, kind: str, text: str) -> bool:
    """A bare figure goes to a field of a special kind only when the words name that kind, or the
    figure has its form: the 30 of "bus pass 30" is not a priority."""
    _, _, special = kind.partition("@")
    if not kind.startswith("value@") or not re.fullmatch(r"[\d.,+() -]+", value):
        return True
    return special in text.lower() or special == "phone" and len(re.sub(r"\D", "", value)) >= 5


def _fill(model, text: str, tool: Tool, action: str, sure: float, moment: datetime, stated) -> tuple[Request, int]:
    """(the request read for this store, how many stated things the store cannot keep)."""
    out = Request(tool.name, action, _spans(model, text, tool), sure, text)
    _read_times(out, tool, moment)
    kinds = {n: k.split("@")[0] for n, k in tool.fields.items()}
    main = main_field(tool)
    first, back = (next((n for n, k in tool.fields.items() if k == kind), "") for kind in ("date", "date@return"))
    if back in out.when and first in out.when and out.when[back] < out.when[first]:     # nobody is back before leaving
        for held in (out.when, out.values):
            held[first], held[back] = held[back], held[first]
    if main in out.values:      # "metformin 500mg": a figure right after the name belongs to it when no field takes it
        numbers = " ".join(v for n, v in out.values.items() if kinds[n] in ("money", "number"))
        tail = re.match(r"\s*(\d+(?:\.\d+)?[a-z]+)\b", text[text.find(out.values[main]) + len(out.values[main]):], re.IGNORECASE)
        if tail and tail.group(1) not in numbers and not any(tail.group(1) in out.values.get(n, "") for n in out.when):
            out.values[main] += tail.group(0)
    kept = " ".join(v for n, v in out.values.items() if n == main or kinds[n] in ("money", "number", "value"))
    lost = len(stated.figures - reading.figures(kept))
    lost += stated.day is not None and not any(kinds[n] == "date" for n in out.when)
    lost += stated.at is not None and not any(kinds[n] == "time" for n in out.when)
    # a store that is given a day or a place and no name for what it is has not understood the words
    return out, lost + (action == "create" and bool(out.values) and bool(main) and main not in out.values)


def understand(model, text: str, tools: Sequence[Tool], now: datetime | None = None,
               actions: Sequence[str] | None = None, holds=None, chances: np.ndarray | None = None) -> Request:
    """One request: which tool (or none), then which action, then the values. With `actions` the
    message is known to be about the records, so "none of them" is not an option.
    `holds(tool)`: does it hold a record the message names? `chances`: the stores as already judged."""
    moment = now or datetime.now().astimezone()
    if actions is None:
        options = [None, *tools]
        likely = _softmax(model.scores([text] * len(options), [tool_text(t) for t in options]))
        best = int(likely.argmax())
        tool = options[best]
        if tool is None:
            return Request(NONE, "", sure=float(likely[best]), text=text)
        action, sure = _action(model, text, tool, None)
        out = Request(tool.name, action, _spans(model, text, tool), sure * float(likely[best]), text)
        _read_times(out, tool, moment)
        return out
    if chances is None:
        chances = _stores(model, text, tools, [False] * len(tools))
    names = [float(holds(t)) if holds else 0.0 for t in tools]     # 1: a record's whole name is said; less: part of it
    held = [n >= 1 for n in names]
    if not any(held):
        held = [bool(n) and c >= SLIM for n, c in zip(names, chances)]
    action, sure = _action(model, text, tools[int(chances.argmax())], actions)
    if action != "create" and any(held):        # what is looked up, changed or removed is where it is kept
        chances = _stores(model, text, tools, held)
        action, sure = _action(model, text, tools[int(chances.argmax())], actions)
    elif action not in CHANGES:     # a question that names the kind of thing: "till my trip"
        said = set(re.findall(r"[a-z]+", text.lower()))
        called = np.array([any(w in said or w + "s" in said for w in t.words) for t in tools])
        if called.any() and not _names_store(text, tools[int(chances.argmax())]):
            chances = np.where(called, np.maximum(chances, 1e-9), 0.0)
            chances = chances / chances.sum()
            action, sure = _action(model, text, tools[int(chances.argmax())], actions)
    best = int(chances.argmax())
    if action not in ("create", "edit"):
        # looking something up and adding it up are both reads: which of the two needs no asking
        share = float(chances[best]) * (sure if action == "delete" else 1.0)
        out = Request(tools[best].name, action, _spans(model, text, tools[best]), share, text)
        _read_times(out, tools[best], moment)
        return out
    if action == "create" and not any(held):
        sure = 1.0 - _chance(model, text, tools[best], "delete")      # nothing it names is there to be changed
    # new values: of the likely stores, the ones that can keep all that was said
    stated = reading.read(text, moment)
    rivals = [int(i) for i in chances.argsort()[::-1][:RIVALS] if chances[i] >= SLIM] or [best]
    read = {}
    for i in rivals:
        read[i] = _fill(model, text, tools[i], action, sure, moment, stated)
        if not read[i][1] and chances[i] >= UNSURE:
            break
    least = min(lost for _, lost in read.values())
    able = [i for i in read if read[i][1] == least]
    share = float(chances[able[0]]) / sum(float(chances[i]) for i in able)
    out = read[able[0]][0]
    by_name = {t.name: at for at, t in enumerate(tools)}
    if action == "create" and held[by_name[out.tool]] and set(out.values) <= {main_field(tools[by_name[out.tool]])}:
        # "mark the gym as cancelled": it is there already and nothing new is said of it
        tool = tools[by_name[out.tool]]
        if _chance(model, text, tool, "create") < PLAINLY:
            out.action = max(("edit", "delete"), key=lambda a: _chance(model, text, tool, a))
    if action == "create" and least:        # no store keeps all that was said: nothing is written on a guess
        out.sure, out.lost = 0.0, True
    if out.action == "create":
        kept = tools[by_name[out.tool]]
        out.also = leftover.rest(text, out.values.values(), (kept.name, *kept.words, *kept.fields, *kept.vocabulary))
    if out.sure:                    # 0 when it repeats and the store cannot hold that
        out.sure = sure * share
    return out


def _chance(model, text: str, tool: Tool, action: str) -> float:
    if action not in tool.actions:
        return 0.0
    chances = _softmax(model.scores([text] * len(CHANGES), [action_text(tool, a) for a in CHANGES]))
    return float(chances[CHANGES.index(action)])


def _last(day: date, said: str, moment: datetime) -> date:
    """A day read as a coming one, for something that already took place: the one before it."""
    if day <= moment.date() or re.search(r"\b(?:tomorrow|next|in|\d{4})\b", said):
        return day
    if re.search(r"\b(?:mon|tue|wed|thu|fri|sat|sun)", said, re.IGNORECASE):
        return day - timedelta(days=7 * ((day - moment.date()).days // 7 + 1))
    months = 1 if re.fullmatch(r"\D*\d{1,2}(?:st|nd|rd|th)?", said.strip()) else 12     # "the 20th", "20 march"
    year, month = divmod(day.year * 12 + day.month - 1 - months, 12)
    return day.replace(year=year, month=month + 1, day=min(day.day, monthrange(year, month + 1)[1]))


def _read_times(out: Request, tool: Tool, moment: datetime) -> None:
    """The dates and times of a request, read by code. Its own words first, then with the word
    before them ("in" 2 hours); something new also takes what the whole message says."""
    whole = read_when(out.text, moment) if out.action == "create" else None
    for name, kind in tool.fields.items():
        plain, kind = "@" not in kind, kind.split("@")[0]
        if kind not in ("date", "time"):
            continue
        value = out.values.get(name, "").strip()
        if not value:
            stamp = whole and not whole.problem and (whole.start if kind == "time" else whole.day_stated and whole.day)
            if stamp and plain and name in ("date", "due", "time"):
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
        if name not in out.when and kind == "date":
            period = read_period(value, moment)
            if isinstance(period, Period) and out.action == "create":       # "for january": no day to write down, so kept in words
                out.values.pop(name)
                if (main := main_field(tool)) and main not in out.values:
                    out.values[main] = value
            elif isinstance(period, Period) and out.action in ("query", "total"):
                out.when[name] = period.start.isoformat()
                out.until[name] = period.end.isoformat()
    if out.action in ("query", "total"):
        _read_span(out, tool, moment)
    if tool.happened:
        for name, stamp in out.when.items():
            if tool.fields[name].startswith("date") and name not in out.until:
                out.when[name] = _last(date.fromisoformat(stamp[:10]), out.values.get(name, ""), moment).isoformat()
    if whole and whole.repeat:
        slot = next((n for n, k in tool.fields.items() if k == "value@repeat"), "")
        if slot:
            out.values[slot] = out.values.get(slot) or whole.repeat
        else:
            out.sure = 0.0      # it repeats and this store cannot hold that: not to be half saved


_PERIOD = re.compile(r"\b(?:this|next|last)\s+(?:week|month|year|weekend)\b", re.I)


def _read_span(out: Request, tool: Tool, moment: datetime) -> None:
    """The days a question is about when the head marked none or only the first: "this month",
    "friday and saturday"."""
    name = next((n for n, k in tool.fields.items() if k == "date"), "")
    if not name:
        return
    said = _PERIOD.search(out.text)
    if name not in out.when and said and isinstance(period := read_period(said.group(0), moment), Period):
        out.when[name], out.until[name], out.values[name] = period.start.isoformat(), period.end.isoformat(), said.group(0)
    also = re.search(re.escape(out.values.get(name) or "\0") + r"\s+(?:and|to|or)\s+(\w+)", out.text)
    if also and name in out.when and name not in out.until and (day := read_when(also.group(1), moment).day):
        out.until[name] = day.isoformat()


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


_ASKS = re.compile(r"\s*(?:and\s+)?(?:what|whats|when|who|whos|where|which|how|is|are|do|did|does|show|list|tell)\b", re.I)


def _parts(text: str, moment: datetime) -> list[str]:
    """The things asked for. In something being saved, "12 batteries and 2 chargers" is two."""
    out = []
    for part in goals.split(text):
        out += re.split(r"(?<=[a-z])\s+and\s+(?=\d+\s+[a-z])", part) if re.search(r"\d+\s+[a-z]", part) else [part]
    return out


def _together(model, parts: Sequence[str], tools: Sequence[Tool]) -> list[np.ndarray | None]:
    """The stores of parts said in one breath: "coffee 3.20 and taxi 15" leaves the second one's
    store out. A part unsure of its own is judged along with the part next to it."""
    alone = [_stores(model, p, tools, [False] * len(tools)) for p in parts]
    out: list[np.ndarray | None] = []
    for at, own in enumerate(alone):
        near = [alone[i] for i in (at - 1, at + 1) if 0 <= i < len(alone)]
        if own.max() < UNSURE and near:
            other = max(near, key=lambda c: float(c.max()))
            joint = own * other
            own = joint / joint.sum()
        out.append(own)
    return out


def understand_all(model, text: str, tools: Sequence[Tool],
                   recent: Sequence[tuple[str, str]] = (),
                   now: datetime | None = None, actions: Sequence[str] | None = None,
                   holds=None) -> list[Request]:
    """Every request in a message, in order; each may point back at the ones before it."""
    by_name = {t.name: t for t in tools}
    seen = list(recent)
    out: list[Request] = []
    moment = now or datetime.now().astimezone()
    saving = actions is not None and "create" in actions
    parts = _parts(text, moment) if saving else goals.split(text)
    if actions and not saving and not all(_ASKS.match(p) for p in parts[1:]):
        parts = [text]      # "on coffee and groceries together", "her name and birthday": one question
    stores = _together(model, parts, tools) if saving and len(parts) > 1 else [None] * len(parts)
    for part, chances in zip(parts, stores):
        got = understand(model, part, tools, now, actions,
                         holds and (lambda tool, part=part: holds(tool, part)), chances)
        before = out[-1] if saving and out else None
        if before and before.action == "create" and got.action != "create" and got.sure < UNSURE:
            # "paid the phone bill 40 and internet 30": the second is said the way the first was
            got = understand(model, part, tools, now, ("create",), None, chances)
        if before and got.tool == before.tool and got.action == "create" and not got.values and _REFERENCE.search(part):
            continue        # "and put it on my calendar": what was just read, once
        if got.tool != NONE:
            got = resolve(got, by_name[got.tool], seen)
            main = got.values.get("title") or got.values.get("item")
            if main:
                seen.append((got.tool, main))
        out.append(got)
    real = [r for r in out if r.tool != NONE]
    if saving:
        _share_day(real, by_name)
        real = [one for r in real for one in _each(r, by_name[r.tool])]
    return real or out[:1]


def _share_day(requests: Sequence[Request], by_name: dict[str, Tool]) -> None:
    """"coffee 3.20 and taxi 15 yesterday": one day, said once, for the additions beside it."""
    for at in range(len(requests) - 2, -1, -1):
        one, after = requests[at], requests[at + 1]
        if one.action != "create" or after.action != "create" or one.tool != after.tool:
            continue
        for name, kind in by_name[one.tool].fields.items():
            if kind == "date" and name in after.when and name not in one.when:
                one.when[name], one.values[name] = after.when[name], after.values[name]


def _each(request: Request, tool: Tool) -> list[Request]:
    """"milk, eggs" on a list of single things: one addition for each."""
    main = main_field(tool)
    names = [x.strip() for x in request.values.get(main, "").split(",") if x.strip()]
    if not tool.listed or request.action != "create" or len(names) < 2 or len(request.values) > 1:
        return [request]
    return [replace(request, values={main: n}, when={}, until={}, choices={}) for n in names]
