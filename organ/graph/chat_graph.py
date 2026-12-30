"""The chat as one loop graph: every earlier request, call and result, and the new message on top.

A turn does not go back to what was replied before. It goes back to what was done: the calls, with
the values they were given, and what came back. Nothing in the graph is edited; a new message only
adds to it. An argument the message leaves out may be taken from an earlier node, and then says
which. Proven in proofs/RebarChatGraph.lean, tied to this file by tests/test_chat_graph_lean.py.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

from organ.graph.turn_graph import TurnGraph


class Held(NamedTuple):
    """A value some call was given or brought back."""
    call: int               # which call of the chat, counted from 0
    names: frozenset        # the words that name it: its key, the keys above it, the tool
    key: tuple              # the words of its own key
    value: Any
    node: str


def words(name: str) -> tuple[str, ...]:
    return tuple(w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name))


def _leaves(value: Any, path: tuple[str, ...] = ()) -> Iterator[tuple[tuple[str, ...], Any]]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, (*path, str(k)))
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v, path)
    elif value is not None and path:
        yield path, value


def _result(content: Any) -> tuple[Any, bool]:
    """(what came back, did it fail)."""
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            return content, content.lstrip().lower().startswith(("error", "traceback"))
    return content, isinstance(content, dict) and bool(content.get("error"))


def build(messages: list[dict[str, Any]], text_of: Callable[[dict], str]) -> TurnGraph:
    """The graph of a chat whose tools the client runs."""
    graph, asked, calls = TurnGraph(), "", {}
    for message in messages:
        role = message.get("role")
        if role == "user":
            asked = graph.request(text_of(message), parents=(asked,) if asked else ())
        for call in message.get("tool_calls") or [] if asked else []:
            made = call.get("function") or {}
            calls[call.get("id")] = graph.add("call", {
                "tool": made.get("name", ""), "args": json.loads(made.get("arguments") or "{}")}, "planner", for_=asked)
        if role == "tool" and message.get("tool_call_id") in calls:
            back, failed = _result(message.get("content"))
            node = calls.pop(message["tool_call_id"])
            graph.add("miss" if failed else "evidence", {"value": back, "status": "failed" if failed else "done"},
                      "tool", for_=asked, parents=(node,))
    return graph


def held(graph: TurnGraph) -> list[Held]:
    """Every value of a call that worked, oldest first: what it was given, then what it brought."""
    nodes, out = graph.nodes(), []
    order = [i for i, n in nodes.items() if n["kind"] == "call"]
    for n in nodes.values():
        if n["kind"] != "evidence" or n["data"].get("status") != "done" or not n["parents"]:
            continue
        made = nodes[n["parents"][0]]
        tool, at = words(made["data"]["tool"]), order.index(made["id"])
        for source, value in ((made, made["data"]["args"]), (n, n["data"]["value"])):
            for path, leaf in _leaves(value):
                out.append(Held(at, frozenset((*tool, *(w for k in path for w in words(k)))), words(path[-1]), leaf, source["id"]))
    return sorted(out, key=lambda h: h.call)


def names(one: Held, param: str, tool: str) -> bool:
    """Is this value what the parameter is called? `order_id` is the `id` that `create_order` gave.
    A bare `id` says nothing of what: the tools must share a word."""
    wanted = words(param)
    if not wanted or one.key[-1:] != wanted[-1:]:
        return False
    return set(wanted) <= one.names if len(wanted) > 1 or wanted != ("id",) else bool(set(words(tool)) & (one.names - {"id"}))


def supply(values: list[Held], fits: Callable[[Any], tuple[bool, Any]], named: Callable[[Held], bool]) -> tuple[Any, str] | None:
    """(value, node) for something the message left out: from the latest call that holds it, and
    only when that call holds one. Two different ones are a question for the person."""
    able = [(h.call, got, h.node) for h in values if named(h) for ok, got in (fits(h.value),) if ok]
    if not able:
        return None
    last = max(call for call, _, _ in able)
    of_last = [(got, node) for call, got, node in able if call == last]
    return of_last[-1] if all(got == of_last[0][0] for got, _ in of_last) else None
