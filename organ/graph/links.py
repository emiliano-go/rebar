"""Which earlier turns a request hangs on. The step head reads those and no others.

A long chat is mostly about other things. What is read must not grow with it, nor change because of
it. So the first round of the loop links the request to the turns that matter:
  - the head reads what the request points at ("it", "the other one", "the same", a thing in other
    words) from a short list of turns that code lays side by side: the likest and the newest;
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


def shortlist(said: set[str], word_turns: dict[str, set[int]], turns: list[int]) -> list[int]:
    """The turns the head is shown, oldest first: those that share most with the request, a word
    counting less the more turns have it, and the newest. It only bounds what is read; the head chooses."""
    score: dict[int, float] = {}
    for w, of in rare(word_turns, len(turns)).items():
        if w in said:
            for t in of:
                score[t] = score.get(t, 0.0) + 1.0 / len(of)
    likest = sorted(score, key=lambda t: (-score[t], -t))[:SHOWN - NEWEST]
    return sorted({*likest, *turns[-NEWEST:]})


SHOWN, NEWEST = 10, 4
CARD = 150          # characters of one turn on the short list


def card(nodes: list[dict]) -> str:
    """One turn on the short list: what was asked, and the things it was about."""
    asked = next((" ".join(n["data"]["text"].split()) for n in nodes if n["kind"] == "request"), "")
    held = [str(v) for n in nodes if n["kind"] == "call" for _p, v in chat_graph._leaves(n["data"]["args"])]
    text = asked[:CARD - 50] + (" (%s)" % ", ".join(dict.fromkeys(held)) if held else "")
    return " ".join(text.split())[:CARD]


def choose(turns: list[int], named: set[int], holds: list[list[int]], states: dict[int, set[str]]) -> set[int]:
    """The turns to read, of `turns` in order. `named`: those the head says it points at, and those that hold a thing it names;
    `holds`: for each value wanted the turns that brought one; `states`: the keys each turn brought back."""
    out = set(named) | {max(h) for h in holds if h}
    keys = set().union(*(states.get(t, set()) for t in out)) if out else set()
    return out | {max(t for t in turns if k in states.get(t, set())) for k in keys}


def linked(graph: TurnGraph, tools: list[dict], point: Callable[[str, list[tuple[int, str]]], set[int]]) -> set[int]:
    """`point`: the head, given the request and the short list as (turn, card), says which it hangs on."""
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
    shown = [(t, card(by_turn[t])) for t in shortlist(set(said.split()), word_turns, turns)]
    if shown:
        named |= point(" ".join(" ".join(n["data"]["text"].split()) for n in by_turn[now] if n["kind"] == "request"), shown)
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
