"""A message that corrects where to look: "no, it's in my docs". It asks nothing itself. The question is
an earlier one, on the past graph, and the loop asks it again in the place named and nowhere else.

Who reads such a message is not decided here: `Reader` is what big_loop.run is given. Here is what a
reader may choose from (`earlier`), and what the loop does with its choice.

Proof: proofs/RebarElsewhere.lean models `earlier`, the place filter (`only`: no move that saves runs
there) and `again`; tests/test_elsewhere.py::test_the_same_in_lean runs both on the same random chats.
Not modelled there: `reader` and the step head that chooses the question.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from organ.graph.turn_graph import TurnGraph

# which moves look in a place. No other move runs for a question that is asked again there
PLACES = {"documents": ("received", "documents", "find_file", "models"),
          "records": ("records", "input", "memory", "schedule", "learn"),
          "web": ("web",)}


class Asked(NamedTuple):
    """An earlier question of the chat."""
    node: str                   # its request on the past graph
    text: str                   # as it was last understood, not as a correction words it
    answered: bool
    looked: tuple[str, ...]     # the places that reported on it
    by: str = ""                # the one its answer came from, when it was one of them


@dataclass(frozen=True)
class Again:
    """What a reader makes of a message: ask that one again, there."""
    node: str
    place: str
    change: str = ""            # words of this message that change the question: "the 2025 one"
    files: tuple[str, ...] = ()     # only in these: the person was asked which file, and said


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
        by = next((p for p, moves in PLACES.items() if held and held[-1]["data"].get("move") in moves), "")
        out.append(Asked(meant["id"], meant["data"]["text"], bool(held), tuple(p for p, moves in PLACES.items() if ran & set(moves)), by))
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




# the places as the step head sees them: tools that each take a question
_ABOUT = {"documents": "Look for the answer to a question in the person's own files, notes and papers",
          "records": "Look for the answer to a question in what the person told the assistant to keep: expenses, lists, appointments, facts",
          "web": "Look for the answer to a question on the internet"}
TOOLS = [{"name": "search_" + place, "description": about, "parameters": {"type": "object", "required": ["question"], "properties": {
    "question": {"type": "string", "description": "the question to find the answer to"}}}} for place, about in _ABOUT.items()]


def as_steps(past: TurnGraph, message: str) -> tuple[TurnGraph, dict[str, Asked]]:
    """The earlier questions as the searches they were, what each brought, and the message on top: the
    form the step head reads. Also which question each search stands for."""
    graph, stands, options = TurnGraph(), {}, earlier(past)[::-1]
    nodes = past.nodes()

    def put(turn: int, kind: str, data: dict, for_: str = "", parents: tuple = ()) -> str:
        ident = "n%d" % (len(graph.nodes(live_only=False)) + 1)
        graph.commit("elsewhere", [["node", {"id": ident, "kind": kind, "data": data, "for": for_, "parents": list(parents), "turn": turn, "of": "", "was": ident}]])
        return ident
    for turn, one in enumerate(options):
        asked = put(turn, "request", {"text": one.text, "needs": "", "required": True})
        said = [n["data"]["text"] for n in nodes.values() if n["turn"] == nodes[one.node]["turn"] and n["kind"] in ("evidence", "value")]
        places = one.looked if one.by or not one.answered else (*one.looked, "")     # answered by another organ: a sum, the clock
        for place in places or ("",):
            gave = one.answered and place == one.by
            call = put(turn, "call", {"tool": "search_" + place if place else "look", "args": {"question": one.text}}, asked)
            stands[call] = one
            put(turn, "evidence" if gave else "miss", {"value": {"found": said[-1][:SAID]} if gave and said else "nothing found",
                                                       "status": "done" if gave else "failed"}, asked, (call,))
    put(len(options), "request", {"text": message, "needs": "", "required": True})
    return graph, stands


SAID = 160      # of what a search brought, as much as tells it apart


def reader(head: Any) -> Reader:
    """The step head as the reader: does this message want an earlier question looked up in a place?
    A question the message itself asks is none of that, and goes the usual way."""
    def read(message: str, past: TurnGraph) -> Again | None:
        if not earlier(past):
            return None
        graph, stands = as_steps(past, message)
        name = head.next(graph, TOOLS)
        tool = next((t for t in TOOLS if t["name"] == name), None)
        if tool is None:
            return None
        args, origins, lacks = head.values(graph, tool)
        one = None if lacks else stands.get(origins.get("question", ""))
        return Again(one.node, name.removeprefix("search_")) if one and args["question"] == one.text else None
    return read
