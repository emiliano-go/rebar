"""A message that corrects where to look: "no, it's in my docs". It asks nothing itself. The question is
an earlier one, on the past graph, and the loop asks it again in the place named and nowhere else.

Who reads such a message is not decided here: `Reader` is what big_loop.run is given. Here is what a
reader may choose from (`earlier`), and what the loop does with its choice.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from organ.graph.turn_graph import TurnGraph

# which moves look in a place. No other move runs for a question that is asked again there
PLACES = {"documents": ("received", "documents", "models"),
          "records": ("records", "input", "memory", "schedule", "learn"),
          "web": ("web",)}


class Asked(NamedTuple):
    """An earlier question of the chat."""
    node: str                   # its request on the past graph
    text: str                   # as it was last understood, not as a correction words it
    answered: bool
    looked: tuple[str, ...]     # the places that reported on it


@dataclass(frozen=True)
class Again:
    """What a reader makes of a message: ask that one again, there."""
    node: str
    place: str
    change: str = ""            # words of this message that change the question: "the 2025 one"


Reader = Callable[[str, TurnGraph], "Again | None"]


def earlier(past: TurnGraph) -> list[Asked]:
    """The questions that can be asked again, newest first. A request that changed an entry is not one:
    it must not run twice. Taking in the file a question came with changes no entry."""
    nodes, turns = past.nodes(), {}
    for n in nodes.values():
        turns.setdefault(n["turn"], []).append(n)
    out = []
    for mine in turns.values():
        asked = [n for n in mine if n["kind"] == "request"]
        if not asked or any(n["kind"] == "change" and isinstance(n["data"]["after"] or n["data"]["before"], dict) for n in mine):
            continue
        held = [n for n in mine if n["kind"] in ("evidence", "value") and n["data"].get("status") == "done"]
        # a turn that itself asked an earlier question again stands for that question
        meant = next((n for n in asked if n["parents"]), None) or (nodes.get(held[-1]["for"]) if held else None) or asked[0]
        ran = {n["data"].get("move") for n in mine if n["kind"] != "request"}
        out.append(Asked(meant["id"], meant["data"]["text"], bool(held), tuple(p for p, moves in PLACES.items() if ran & set(moves))))
    return out[::-1]


def question(past: TurnGraph, again: Again, message: str) -> str:
    """The earlier question, with the change when the message brings one. Every word is the person's."""
    one = next((a for a in earlier(past) if a.node == again.node), None)
    if one is None or again.place not in PLACES:
        raise ValueError("not a question of this chat, or no such place: %r" % (again,))
    if again.change and again.change not in message:
        raise ValueError("the change is not in the message: %r" % again.change)
    return "%s, %s?" % (one.text.rstrip(" ?.!"), again.change) if again.change else one.text


def only(place: str) -> Callable[[str, Sequence[Any]], tuple[dict, list]]:
    """The picker for a question asked again: that place's moves, and none of them may save."""
    def pick(_part: str, moves: Sequence[Any]) -> tuple[dict, list]:
        chosen = [replace(m, writes=lambda _p: False) for m in moves if m.name in PLACES[place]]
        return {"kind": "lookup", "sure": 1.0, "second": "", "saves": False, "free": (), "place": place}, chosen
    return pick


