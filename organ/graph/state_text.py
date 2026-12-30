"""The loop graph as the step head reads it: the request in hand, what was done for it, what was done
before, and what is missing. It is the only context there is.

Every value written here remembers its node and what it was before it was written, so a head that
points at it hands over the value itself, whole and of its own type, and says where it stood. What
does not fit is left out by whole steps, oldest first, and `cut` says how many: nothing is cut
in the middle and nothing goes unsaid.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from organ.graph import chat_graph
from organ.graph.turn_graph import TurnGraph

LIMIT = 900         # characters: with a page of tools it stays inside what the head reads at once
VALUES = 10         # values of one result written out; those wanted come first
LONG = 90           # characters of one value
WINDOW, OVER = 600, 120      # a long request is read a window at a time, each with the same steps


class Mark(NamedTuple):
    start: int
    end: int
    value: Any
    node: str
    key: str


@dataclass
class StateText:
    text: str = ""
    marks: list[Mark] = field(default_factory=list)
    request: tuple[int, int] = (0, 0)       # where the request in hand stands
    cut: int = 0                            # steps left out

    def at(self, start: int, end: int) -> Mark | None:
        """The one value these characters point into, or None: the words are the person's own."""
        hit = [m for m in self.marks if m.start < end and start < m.end]
        return max(hit, key=lambda m: min(end, m.end) - max(start, m.start)) if hit else None


class _Line:
    def __init__(self) -> None:
        self.text, self.marks = "", []

    def say(self, words: str) -> None:
        self.text += words

    def value(self, key: str, value: Any, node: str) -> None:
        shown = " ".join(str(value).split())
        shown = shown if len(shown) <= LONG else shown[:LONG].rsplit(" ", 1)[0]
        self.say(key.replace("_", " ") + " ")
        self.marks.append(Mark(len(self.text), len(self.text) + len(shown), value, node, key))
        self.say(shown)


def _values(line: _Line, held: Any, node: str, wanted: Callable[[str], bool]) -> None:
    leaves = [(p[-1], v) for p, v in chat_graph._leaves(held if isinstance(held, dict) else {"value": held}) if str(v).strip()]
    first = [x for x in leaves if wanted(x[0])]
    shown = (first + [x for x in leaves if not wanted(x[0])])[:VALUES]
    for i, (key, value) in enumerate(shown):
        line.say(", " if i else " ")
        line.value(key, value, node)
    if not shown:
        line.say(" nothing")
    elif len(leaves) > len(shown):
        line.say(", and %d more" % (len(leaves) - len(shown)))


def _call(node: dict, back: dict | None, wanted) -> _Line:
    line = _Line()
    line.say(node["data"]["tool"] + " with")
    _values(line, node["data"]["args"], node["id"], wanted)
    if back is None:
        line.say("; waiting")
    else:
        line.say("; failed:" if back["kind"] == "miss" else "; gave")
        _values(line, back["data"]["value"], back["id"], wanted)
    return line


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


def all_(graph: TurnGraph, limit: int = LIMIT, wanted: Callable[[str], bool] = lambda _key: False) -> list[StateText]:
    """The graph's text, once for each window of the request."""
    nodes = graph.requests()
    if not nodes:
        return [StateText()]
    now = max(n["turn"] for n in nodes.values())
    asked = " ".join([n for n in nodes.values() if n["turn"] == now][0]["data"]["text"].split())
    return [write(graph, limit, wanted, part) for part in windows(asked)]


def write(graph: TurnGraph, limit: int = LIMIT, wanted: Callable[[str], bool] = lambda _key: False, part: str | None = None) -> StateText:
    """`graph`: the chat with the request in hand as its last turn (chat_graph.whole or State.known).
    `wanted`: is a value of this name what is being looked for? Those are written first."""
    nodes = graph.nodes()
    if not nodes:
        return StateText()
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
                out.append(_call(n, back.get(n["id"]), wanted))
            elif n["kind"] == "miss" and n["data"].get("needs"):
                line = _Line()
                line.say("missing: %s for %s" % (n["data"]["needs"].replace("_", " "), n["data"]["tool"]))
                out.append(line)
            elif n["id"] in own:
                line, step = _Line(), own[n["id"]]
                line.say(step.did + ":")
                _values(line, step.after or step.before or (list(step.rows) or {"asked": step.asked, "found": list(step.found[:2])}), n["id"], wanted)
                out.append(line)
        return out

    def asked(turn: int) -> str:
        return " ".join(next((n["data"]["text"] for n in turns[turn] if n["kind"] == "request"), "").split())

    out = StateText()

    def put(line: _Line | str) -> None:
        base = len(out.text)
        if isinstance(line, str):
            out.text += line
            return
        out.text += line.text
        out.marks += [m._replace(start=m.start + base, end=m.end + base) for m in line.marks]

    request = asked(now) if part is None else part
    out.request = (0, len(request))
    put(request)
    mine, room = lines(now), limit - len(request)
    keep = len(mine)                # what was done for this request goes in first, newest kept
    while keep and sum(len(x.text) + 8 for x in mine[len(mine) - keep:]) > max(room, 300):
        keep -= 1
    out.cut += len(mine) - keep
    for line in mine[len(mine) - keep:]:
        put(" | now ")
        put(line)
    earlier = {t: lines(t) for t in turns if t != now}
    # the turns that hold what is looked for, then the newest
    for turn in sorted(earlier, key=lambda t: (any(wanted(m.key) for x in earlier[t] for m in x.marks), t), reverse=True):
        block: list[_Line | str] = [" | before asked: " + asked(turn)[:200]]
        for line in earlier[turn]:
            block += [" | before ", line]
        if len(out.text) + sum(len(x if isinstance(x, str) else x.text) for x in block) > limit:
            out.cut += len(block) // 2 + 1
            continue
        for x in block:
            put(x)
    return out
