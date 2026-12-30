"""The loop graph as the step head reads it: the request in hand, what was done for it, what was done
before, and what is missing. It is the only context there is.

It is written in pages, each with the request on it. The first holds what was done for this request,
then the earlier steps that hold something the request names or that is being looked for, then the
newest; the next pages hold the rest in the same order. Every value of the graph stands on some page
(proofs/RebarPages.lean), so what is looked for can always be found, and a short look stays short
however long the chat is. Every value remembers its node and what it was before it was written: a
head that points at it hands over the value itself, whole and of its own type.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from organ.graph import chat_graph
from organ.graph.turn_graph import TurnGraph

LIMIT = 900         # characters of a page: with a page of tools it stays inside what the head reads at once
LINE = 320          # characters of one line; a step with more to say goes on in the next
LONG = 90           # characters of a value; a longer one is a text, written in pieces
WINDOW, OVER = 600, 120      # a long request is read a window at a time


class Mark(NamedTuple):
    start: int
    end: int
    value: Any
    node: str
    key: str
    piece: bool = False         # a piece of a long text


@dataclass
class StateText:
    text: str = ""
    marks: list[Mark] = field(default_factory=list)
    request: tuple[int, int] = (0, 0)       # where the request in hand stands
    cut: int = 0                            # lines that stand on later pages

    def at(self, start: int, end: int) -> Mark | None:
        """The one value these characters point into, or None: the words are the person's own."""
        hit = self.all(start, end)
        return max(hit, key=lambda m: min(end, m.end) - max(start, m.start)) if hit else None

    def all(self, start: int, end: int) -> list[Mark]:
        return [m for m in self.marks if m.start < end and start < m.end]


class _Line:
    def __init__(self, words: str = "") -> None:
        self.text, self.marks = words, []

    def value(self, key: str, shown: str, value: Any, node: str, piece: bool) -> None:
        self.text += key.replace("_", " ") + " "
        self.marks.append(Mark(len(self.text), len(self.text) + len(shown), value, node, key, piece))
        self.text += shown


def _pieces(text: str, size: int) -> list[str]:
    """The text in pieces that end between words."""
    out = []
    while len(text) > size:
        end = text.rfind(" ", 1, size + 1)
        end = end if end > 0 else size
        out.append(text[:end])
        text = text[end:].lstrip()
    return [*out, text]


def _lines(parts: list[tuple[str, Any, str]], more: str, wanted: Callable[[str], bool], end: str = "") -> list[_Line]:
    """A step in lines. `parts`: (words before, what is held, its node); `more` begins every line
    after the first. Values looked for come first; none is left out."""
    out = [_Line()]
    for words, held, node in parts:
        out[-1].text += words
        leaves = [(p[-1], v) for p, v in chat_graph._leaves(held if isinstance(held, dict) else {"value": held}) if str(v).strip()]
        first = True
        for key, value in sorted(leaves, key=lambda x: not wanted(x[0])):
            shown = _pieces(" ".join(str(value).split()), LONG)
            for one in shown:
                if not first and len(out[-1].text) + len(key) + len(one) > LINE:
                    out.append(_Line(more))
                    first = True
                out[-1].text += " " if first else ", "
                out[-1].value(key, one, value, node, len(shown) > 1)
                first = False
        if not leaves:
            out[-1].text += " nothing"
    out[-1].text += end
    return out


def _call(node: dict, back: dict | None, wanted) -> list[_Line]:
    tool = node["data"]["tool"]
    parts = [(tool + " with", node["data"]["args"], node["id"])]
    if back is not None:
        parts.append(("; failed:" if back["kind"] == "miss" else "; gave", back["data"]["value"], back["id"]))
    return _lines(parts, tool + " also", wanted, "; waiting" if back is None else "")


def windows(request: str) -> list[str]:
    """The request whole, or in overlapping pieces that end between words."""
    out, at = [], 0
    while len(request) - at > WINDOW:
        end = request.rfind(" ", at + OVER + 1, at + WINDOW)
        end = end if end > 0 else at + WINDOW
        out.append(request[at:end])
        back = request.find(" ", end - OVER, end)
        at = back + 1 if back > 0 else end
    return [*out, request[at:]]


def pack(lines: list[tuple[int, bool]], room: int) -> list[list[int]]:
    """Which lines go on which page: `lines` as (size, is it of this request), the nearest first. A
    line that does not fit waits for the next page, and after an earlier turn's no other goes before
    it; the first of a page always goes on it. No line is lost and none stands twice."""
    left, out = list(range(len(lines))), []
    while left or not out:
        free, page, rest = room, [], []
        for i in left:
            size, near = lines[i]
            if size <= free or not page:
                page.append(i)
                free = max(free - size, 0)
            else:
                rest.append(i)
                free = free if near else 0
        out.append(page)
        left = rest
    return out


def pages(graph: TurnGraph, limit: int = LIMIT, wanted: Callable[[str], bool] = lambda _key: False, part: str | None = None) -> list[StateText]:
    """`graph`: the chat with the request in hand as its last turn (chat_graph.whole or State.known).
    `wanted`: is a value of this name what is being looked for? Those steps come first."""
    nodes = graph.nodes()
    if not nodes:
        return [StateText()]
    turns: dict[int, list[dict]] = {}
    for n in nodes.values():
        turns.setdefault(n["turn"], []).append(n)
    back = {n["parents"][0]: n for n in nodes.values() if n["kind"] in ("evidence", "miss") and n["parents"]}
    own = {s.node: s for s in chat_graph.steps(graph) if s.store != chat_graph.CLIENT}
    now = max(turns)

    def lines(turn: int) -> list[_Line]:
        out = []
        for n in turns[turn]:
            if n["kind"] == "call":
                out += _call(n, back.get(n["id"]), wanted)
            elif n["kind"] == "miss" and n["data"].get("needs"):
                out.append(_Line("missing: %s for %s" % (n["data"]["needs"].replace("_", " "), n["data"]["tool"])))
            elif n["id"] in own:
                step = own[n["id"]]
                held = step.after or step.before or (list(step.rows) or {"asked": step.asked, "found": list(step.found)})
                out += _lines([(step.did + ":", held, n["id"])], step.did + " also:", wanted)
        return out

    def asked(turn: int) -> str:
        return " ".join(next((n["data"]["text"] for n in turns[turn] if n["kind"] == "request"), "").split())

    said = asked(now)
    named = " %s " % " ".join(re.findall(r"\w+", said.lower()))

    def names(line: _Line) -> bool:
        """Does the request name something this line holds?"""
        return any(len(key) > 2 and " %s " % key in named for m in line.marks for key in [" ".join(re.findall(r"\w+", str(m.value).lower()))])

    # (how near, turn, the words in front, the line); a turn's own words are lines too
    order: list[tuple[tuple, int, str, _Line]] = []
    for turn in turns:
        what = [("now", x) for x in lines(turn)] if turn == now else [
            *(("before asked:", _Line(x)) for x in _pieces(asked(turn), LINE)), *(("before", x) for x in lines(turn))]
        about = turn != now and any(names(x) for _, x in what)
        held = any(wanted(m.key) for _, x in what for m in x.marks)
        for at, (front, line) in enumerate(what):
            near = (turn != now, not any(wanted(m.key) for m in line.marks), -at) if turn == now else (True, not about, not held, -turn, at)
            order.append((near, turn, " | %s " % front, line))
    order.sort(key=lambda x: x[0])
    head = said if part is None else part
    out: list[StateText] = []
    left = len(order)
    for some in pack([(len(front) + len(line.text), turn == now) for _, turn, front, line in order], max(limit - len(head), LINE + 20)):
        page, left = [order[i] for i in some], left - len(some)
        # this request's steps in the order they were taken, then the earlier ones as they came
        page = sorted((x for x in page if x[1] == now), key=lambda x: -x[0][-1]) + [x for x in page if x[1] != now]
        state = StateText(head, request=(0, len(head)), cut=left)
        for _near, _turn, front, line in page:
            state.text += front
            state.marks += [m._replace(start=m.start + len(state.text), end=m.end + len(state.text)) for m in line.marks]
            state.text += line.text
        out.append(state)
    return out


def asks(graph: TurnGraph) -> list[str]:
    """The request in hand, in the windows it is read in."""
    nodes = graph.requests()
    if not nodes:
        return [""]
    now = max(n["turn"] for n in nodes.values())
    return windows(" ".join(next(n for n in nodes.values() if n["turn"] == now)["data"]["text"].split()))


def write(graph: TurnGraph, limit: int = LIMIT, wanted: Callable[[str], bool] = lambda _key: False) -> StateText:
    """The first page."""
    return pages(graph, limit, wanted)[0]
