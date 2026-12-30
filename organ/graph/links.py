"""Which earlier turns a request hangs on. The step head reads those and no others.

A long chat is mostly about other things. What is read must not grow with it, nor change because of
it. So the first round of the loop links the request to the turns that matter:
  - the head reads what the request points at ("it", "the other one", "the same", a thing in other
    words). It is shown every earlier turn, what was asked and what came back, page after page;
  - code adds what is exact: a turn that holds a thing the request names whole; for each value the
    tools on offer ask for, the latest turn that brought one of that name; for a state such a turn
    left behind (what is open, what is current), the latest turn that changed it.
The rest stays in the graph. A value found nowhere in these turns is looked for in all of them.
Proven in proofs/RebarLinks.lean, tied by tests/test_links.py.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

from organ.graph import chat_graph
from organ.graph.turn_graph import TurnGraph


def _plain(value: object) -> str:
    return " ".join(re.findall(r"\w+", str(value).lower()))


def _keys(value: object) -> set[str]:
    """Every key in it, also one that now holds nothing: that is a state too."""
    if isinstance(value, dict):
        return {str(k) for k in value} | {k for v in value.values() for k in _keys(v)}
    return {k for v in value for k in _keys(v)} if isinstance(value, list) else set()


def wants(tools: list[dict]) -> list[tuple[str, str]]:
    """(parameter, tool) for what the tools must be given."""
    return [(name, t["name"]) for t in tools for name in (t.get("parameters") or {}).get("required") or ()]


def rare(word_turns: dict[str, set[int]], total: int) -> dict[str, set[int]]:
    """Words that tell turns apart: those of a few turns only. What half the chat says names nothing."""
    return {w: t for w, t in word_turns.items() if len(t) <= max(3, total // 12)}


CARD = 150          # characters of one card
PAGE = 900          # characters of cards side by side


def cards(turn: int, now: int, nodes: list[dict]) -> list[tuple[int, str]]:
    """One earlier turn in short: how long ago, what was asked, what was done and what came back. All
    of it, on as many cards as that takes: whatever a request may point at stands on one."""
    asked = next((" ".join(n["data"]["text"].split()) for n in nodes if n["kind"] == "request"), "")
    parts: list[str] = []
    for n in nodes:
        if n["kind"] == "request":
            continue
        held = {"": n["data"].get("args")} if n["kind"] == "call" else {k: v for k, v in n["data"].items() if k != "status"}
        for path, leaf in chat_graph._leaves(held):
            key = next((k for k in reversed(path) if k and k != "value"), "")
            parts.append(" ".join(("%s %s" % (key.replace("_", " "), leaf)).split()))
    head = "%d ago: " % (now - turn)
    rest = [w for w in [*_cut(asked, CARD - len(head)), *(c for x in dict.fromkeys(parts) for c in _cut(x, CARD - len(head) - 42))] if w]
    out, line = [], ""
    for piece in rest:
        if line and len(head) + len(line) + 2 + len(piece) > CARD:
            out.append((turn, head + line))
            line = asked[:40]
        line += (", " if line else "") + piece
    return [*out, (turn, head + line)]


def _cut(text: str, size: int) -> list[str]:
    """A text in pieces that end between words where they can."""
    out = []
    while len(text) > size:
        at = text.rfind(" ", 1, size)
        at = at if at > 0 else size
        out.append(text[:at].strip())
        text = text[at:].strip()
    return [*out, text]


def pages(shown: list[tuple[int, str]], room: int = PAGE) -> list[list[tuple[int, str]]]:
    """Cards in order on as many pages as they need. None is left out."""
    out: list[list[tuple[int, str]]] = []
    size = 0
    for c in shown:
        if not out or size + len(c[1]) > room:
            out.append([])
            size = 0
        out[-1].append(c)
        size += len(c[1])
    return out


def choose(turns: list[int], named: set[int], holds: list[list[int]], states: dict[int, set[str]]) -> set[int]:
    """The turns to read, of `turns` in order. `named`: those the head says it points at, and those that hold a thing it names;
    `holds`: for each value wanted the turns that brought one; `states`: the keys each turn brought back."""
    out = set(named) | {max(h) for h in holds if h}
    keys = set().union(*(states.get(t, set()) for t in out)) if out else set()
    return out | {max(t for t in turns if k in states.get(t, set())) for k in keys}


def linked(graph: TurnGraph, tools: list[dict], point: Callable[[str, list[list[tuple[int, str]]]], set[int]]) -> set[int]:
    """`point`: the head, given the request and every earlier turn as pages of (turn, card), says
    which it hangs on."""
    nodes = graph.nodes()
    now = max((n["turn"] for n in nodes.values()), default=0)
    said = " %s " % _plain(" ".join(n["data"]["text"] for n in nodes.values() if n["kind"] == "request" and n["turn"] == now))
    turns = sorted({n["turn"] for n in nodes.values()} - {now})
    whole: dict[str, int] = {}              # a thing named whole -> the latest turn that holds it
    word_turns: dict[str, set[int]] = {}
    states: dict[int, set[str]] = {}
    for n in nodes.values():
        turn = n["turn"]
        if turn == now:
            continue
        if n["kind"] == "request":
            texts = [n["data"]["text"]]
        else:
            held = n["data"].get("args") if n["kind"] == "call" else {k: v for k, v in n["data"].items() if k != "status"}
            texts = [leaf for _p, leaf in chat_graph._leaves(held if isinstance(held, dict) else {"value": held})]
            for leaf in map(_plain, texts):
                if len(leaf) > 2 and not isinstance(leaf, bool) and " %s " % leaf in said:
                    whole[leaf] = turn
        for text in texts:
            for w in set(_plain(text).split()):
                if len(w) > 2:
                    word_turns.setdefault(w, set()).add(turn)
        if n["kind"] == "evidence":
            states.setdefault(turn, set()).update(_keys(n["data"].get("value")) - _common(n["data"].get("value")))
    usual = set(word_turns) - set(rare(word_turns, len(turns)))
    named = {t for leaf, t in whole.items() if set(leaf.split()) - usual}
    by_turn: dict[int, list[dict]] = {}
    for n in nodes.values():
        by_turn.setdefault(n["turn"], []).append(n)
    shown = [c for t in turns for c in cards(t, now, by_turn[t])]
    if shown:
        named |= point(" ".join(" ".join(n["data"]["text"].split()) for n in by_turn[now] if n["kind"] == "request"), pages(shown))
    values = [(h, nodes[h.node]["turn"]) for h in chat_graph.held(graph)]
    of_tools = Counter(w for n in {tuple(sorted(chat_graph.words(n["data"]["tool"]))) for n in nodes.values() if n["kind"] == "call"} for w in set(n))
    telling = {w for w, many in of_tools.items() if many <= 3}
    holds = [[t for h, t in values if t != now and chat_graph.names(h, name, tool) and set(chat_graph.words(name) + chat_graph.words(tool)) & h.names & telling]
             for name, tool in wants(tools)]
    return choose(turns, named, holds, states)


def _common(value: object) -> set[str]:
    """Keys of a record that was only looked at: a card says what a thing is, not what is so now.
    A state stands alone in what came back."""
    return _keys(value) if len(_keys(value)) != 1 or "ok" in _keys(value) else set()


def view(graph: TurnGraph, turns: set[int]) -> TurnGraph:
    """The graph with the request in hand and these earlier turns only."""
    now = max((n["turn"] for n in graph.nodes().values()), default=0)
    kept = {i for i, n in graph.nodes(live_only=False).items() if n["turn"] == now or n["turn"] in turns}
    out = TurnGraph()
    for c in graph.commits:
        ops = [op for op in c["ops"] if (op[1]["id"] if op[0] == "node" else op[1]) in kept]
        if ops:
            out.commit(c["move"], ops, c["decision"], c["reason"])
    return out
