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
    """The graph of a chat whose tools the client runs, when there is no record of it."""
    return whole(messages, [], text_of)


def _with_calls(graph: TurnGraph, asked: str, messages: list[dict[str, Any]]) -> TurnGraph:
    """The calls the client ran for one request, and what each brought back, added to its graph."""
    calls: dict = {}
    for message in messages:
        role = message.get("role")
        for call in message.get("tool_calls") or []:
            made = call.get("function") or {}
            calls[call.get("id")] = graph.add("call", {
                "tool": made.get("name", ""), "args": json.loads(made.get("arguments") or "{}")}, "planner", for_=asked)
        if role == "tool" and message.get("tool_call_id") in calls:
            back, failed = _result(message.get("content"))
            node = calls.pop(message["tool_call_id"])
            graph.add("miss" if failed else "evidence", {"value": back, "status": "failed" if failed else "done"},
                      "tool", for_=asked, parents=(node,))
    return graph


def _made(node: dict, nodes: dict[str, dict]) -> dict | None:
    """The client's call this node is the result of."""
    made = nodes.get(node["parents"][0]) if node["parents"] else None
    return made if made and made["kind"] == "call" else None


def held(graph: TurnGraph) -> list[Held]:
    """Every value of a call that worked, oldest first: what it was given, then what it brought."""
    nodes, out = graph.nodes(), []
    order = [i for i, n in nodes.items() if n["kind"] == "call"]
    for n in nodes.values():
        made = _made(n, nodes)
        if made is None or n["kind"] != "evidence":
            continue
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


# ---- Rebar's own chats: the graphs of its past turns, from the record every turn leaves

TAIL = 4_000_000        # how much of the record is looked through, from its end
TURNS = 6
# how a store keeps a row, not what the row says
_TITLES = ("title", "item", "name")
_KEPT = frozenset("id owner tenant space acl valid_from valid_to status tool action lost store source".split())


class Turn(NamedTuple):
    """One past turn: what was asked, as it was finally understood, and what was found for it."""
    asked: str
    found: tuple[str, ...]
    things: tuple[str, ...] = ()        # the entries it saved, changed or found, by their titles


def recorded(path: Any, chat: str, said: list[str]) -> list[dict]:
    """The records of this chat's last turns, oldest first. `said`: the messages the client sent
    before this one; one that left no record (another server, an older version) stands as asked."""
    try:
        with open(path, "rb") as file:
            file.seek(0, 2)
            start = max(0, file.tell() - TAIL)
            file.seek(start)
            lines = file.read().splitlines()[1 if start else 0:]
    except FileNotFoundError:
        lines = []
    turns = [t for t in map(json.loads, lines) if t.get("chat", "") == chat]
    if not said:
        return turns[-TURNS:] if chat else []
    out, end = [], len(turns)
    for text in reversed(said[-TURNS:]):
        at = next((i for i in range(end - 1, -1, -1) if turns[i].get("asked", turns[i]["request"]).strip() == text.strip()), None)
        out.append({"asked": text, "commits": []} if at is None else turns[at])
        end = end if at is None else at
    return out[::-1]


def join(turns: list[dict]) -> TurnGraph:
    """The turns one after another as one graph. Nodes are numbered on; nothing else changes."""
    commits, count = [], 0
    for at, turn in enumerate(turns):
        def named(node: str, base: int = count) -> str:
            return "n%d" % (base + int(node[1:])) if node else node
        mine = turn["commits"] or [{"move": "input", "decision": "", "reason": "", "ops": [
            ["node", {"id": "n1", "kind": "request", "data": {"text": turn["asked"]}, "for": "", "parents": []}]]}]
        for c in mine:
            ops = []
            for op in c["ops"]:
                if op[0] == "node":
                    count += 1
                    ops.append(["node", {**op[1], "id": named(op[1]["id"]), "for": named(op[1]["for"]),
                                         "parents": [named(p) for p in op[1]["parents"]], "turn": at, "of": turn.get("turn", ""), "was": op[1]["id"]}])
                else:
                    ops.append([op[0], named(op[1]), *op[2:]])
            commits.append({**c, "n": len(commits) + 1, "ops": ops})
    return TurnGraph(commits)


def extend(past: TurnGraph, now: TurnGraph) -> TurnGraph:
    """The past with the turn in hand on top of it. Neither is changed."""
    commits = past.commits
    if not now.commits:
        return past
    turn = max((n.get("turn", -1) for n in past.nodes(live_only=False).values()), default=-1) + 1
    count = len(past.nodes(live_only=False))
    mine = join([{"asked": "", "commits": now.commits}]).commits

    def moved(node: str) -> str:
        return "n%d" % (count + int(node[1:])) if node else node
    for c in mine:
        ops = [["node", {**o[1], "id": moved(o[1]["id"]), "for": moved(o[1]["for"]), "parents": [moved(p) for p in o[1]["parents"]], "turn": turn}]
               if o[0] == "node" else [o[0], moved(o[1]), *o[2:]] for o in c["ops"]]
        commits.append({**c, "n": len(commits) + 1, "ops": ops})
    return TurnGraph(commits)


def whole(messages: list[dict[str, Any]], records: list[dict], text_of: Callable[[dict], str]) -> TurnGraph:
    """The one past every round of the loop reads: each earlier turn with what Rebar did in it (its
    own record) and what the client's tools did for it (the messages). `records` (recorded) belong
    to the last requests; the newest message is not past, the calls already made for it are."""
    turns: list[tuple[str, list]] = []
    for message in messages[:-1] if messages and messages[-1].get("role") == "user" else messages:
        if message.get("role") == "user":
            if text_of(message).strip():
                turns.append((text_of(message).strip(), []))
        elif turns:
            turns[-1][1].append(message)
    if not turns:                       # the client sent only this message: the chat is on record
        return join(records)
    out, first = [], len(turns) - len(records)
    for i, (asked, after) in enumerate(turns):
        record = records[i - first] if i >= first else {"asked": asked, "commits": []}
        graph = TurnGraph(record["commits"])
        node = next(iter(graph.requests()), None) or graph.request(asked)
        out.append({**record, "commits": _with_calls(graph, node, after).commits})
    return join(out)


def where(graph: TurnGraph, node: str) -> str:
    """Which turn's node this is: the joined numbers move when the chat grows, this does not."""
    one = graph.nodes(live_only=False)[node]
    return "%s/%s" % (one.get("of") or "turn %d" % one["turn"], one["was"])


def left_open(graph: TurnGraph) -> str:
    """The last request, when nothing was found, done or called for it: a new message may bring
    what it lacked, a value or a tool."""
    nodes = graph.nodes()
    last = max((n["turn"] for n in nodes.values()), default=-1)
    mine = [n for n in nodes.values() if n["turn"] == last]
    if any(n["kind"] == "call" or n["kind"] in ("evidence", "value", "change") and n["data"].get("status") == "done" for n in mine):
        return ""
    return next((n["data"]["text"] for n in mine if n["kind"] == "request"), "")


def _quotes(data: Any) -> Iterator[str]:
    """The sentences a reader picked, wherever its report stands; not those of a try that failed."""
    if isinstance(data, list):
        for one in data:
            yield from _quotes(one)
    elif isinstance(data, dict) and data.get("status", "done") == "done":
        sentences = data.get("sentences") or ()
        yield from (sentences[i]["text"] for i in data.get("picked") or () if i < len(sentences))
        for one in data.values():
            yield from _quotes(one)


def _said_by(node: dict, applied: set[str]) -> Iterator[str]:
    """What a node found, from its data: never the sentence it was told in."""
    data = node["data"]
    if node["kind"] == "change":
        rows = [data.get("after") or data.get("before")] if node["id"] in applied else []
    else:
        inner = data.get("data") or {}
        result = inner.get("result") if isinstance(inner.get("result"), dict) else {}
        rows = [{"value": data.get("value") or None}, {"rows": result.get("records")}, result.get("args")]
        rows.append({"quote": list(_quotes(inner))})
        if isinstance(data.get("value"), (dict, list)):     # what a client's tool brought back
            rows[0] = {"back": data["value"]}
    for row in rows:
        for path, leaf in _leaves(row or {}):
            if isinstance(leaf, str) and not _KEPT & set(path):
                yield leaf


def _things(node: dict, applied: set[str]) -> Iterator[str]:
    data = node["data"]
    if node["kind"] == "change":
        rows = [data.get("after")] if node["id"] in applied else []
    else:
        result = (data.get("data") or {}).get("result")
        rows = result.get("records") or [] if isinstance(result, dict) else []
    for row in rows:
        title = next((row[k] for k in _TITLES if isinstance(row.get(k), str)), None) if isinstance(row, dict) else None
        if title:
            yield title


def talk(graph: TurnGraph) -> list[Turn]:
    """The chat as turns: each with the request as it was answered ("How heavy is the Meridian
    Star?", not "how heavy is it?") and what was found for it."""
    nodes, applied, out = graph.nodes(), graph.applied(), []
    order: dict[int, list[dict]] = {}
    for node in nodes.values():
        order.setdefault(node["turn"], []).append(node)
    for mine in order.values():
        asked = [n for n in mine if n["kind"] == "request"]
        if not asked:
            continue
        held_for = [n for n in mine if n["kind"] in ("evidence", "value", "change") and n["data"].get("status") == "done"]
        answered = nodes.get(held_for[-1]["for"]) if held_for else None
        out.append(Turn((answered or asked[-1])["data"]["text"],
                        tuple(dict.fromkeys(x for n in held_for for x in _said_by(n, applied))),
                        tuple(dict.fromkeys(x for n in held_for for x in _things(n, applied)))))
    return out


def line(did: str, what: dict) -> str:
    """One step in words of the graph: "expenses create: item tent pole, amount 14"."""
    return "%s: %s" % (did, ", ".join("%s %s" % (k.replace("_", " "), v) for k, v in what.items()))


class Step(NamedTuple):
    """Something a past turn did, as the next one can go on from it."""
    node: str
    did: str                    # create | edit | delete | query | document | calculation, or the client's tool
    store: str = ""
    key: str = ""               # the record's own key: the entry itself, not its name
    before: dict | None = None
    after: dict | None = None
    rows: tuple = ()            # the entries it found
    asked: str = ""             # the request it was done for
    found: tuple[str, ...] = ()

    @property
    def line(self) -> str:
        """What the head reads: from the graph's data, never the reply."""
        entry = self.after or self.before
        if self.store == CLIENT:
            return line(self.did, {"with": _short(self.before), "gave": _short(self.after)})
        if entry:
            return line(self.did, _plain(entry))
        if self.rows:
            return " | ".join(line(self.did, _plain(r)) for r in self.rows[:3])
        return line(self.did, {"asked": self.asked, **({"found": self.found[0]} if self.found else {})})


CLIENT = "client"       # the store of a step one of the client's tools did
_SHOWN = 6              # values of a call or a result the line shows


def _short(value: Any) -> str:
    leaves = [(path[-1].replace("_", " "), str(leaf)[:60]) for path, leaf in _leaves(value or {})]
    return ", ".join("%s %s" % x for x in leaves[:_SHOWN]) or "nothing"


def _plain(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in _KEPT and not isinstance(v, (dict, list)) and v not in (None, "")}


def steps(graph: TurnGraph) -> list[Step]:
    """What the chat has done so far, oldest first. A change that never reached the records did not
    happen; an entry taken away again, or edited since, stands as it is now."""
    nodes, applied, out = graph.nodes(), graph.applied(), []
    held: dict[int, list[dict]] = {}
    for n in nodes.values():
        if n["kind"] in ("evidence", "value", "change") and n["data"].get("status") == "done":
            held.setdefault(n["turn"], []).append(n)
    for mine in held.values():
        changes = [n for n in mine if n["kind"] == "change" and n["id"] in applied]
        for n in changes:
            d = n["data"]
            before, after = (d[k] if isinstance(d[k], dict) else None for k in ("before", "after"))
            did = "create" if before is None else "delete" if after is None else "edit"
            out = [s for s in out if (s.store, s.key) != (d["store"], d["key"]) or not s.key]
            out.append(Step(n["id"], did, d["store"], str(d["key"]), before, after))
        if changes:
            continue
        called = [(n, _made(n, nodes)) for n in mine if _made(n, nodes)]
        for n, made in called:
            back = n["data"]["value"]
            out.append(Step(n["id"], made["data"]["tool"], CLIENT, before=made["data"]["args"], after=back if isinstance(back, dict) else {"value": back},
                            asked=nodes[made["for"]]["data"]["text"]))
        if called:
            continue
        mine = [n for n in mine if n["kind"] != "change"]
        if not mine or any(n["kind"] == "change" for n in held[mine[0]["turn"]]):   # it meant to write, and did not
            continue
        last = mine[-1]
        asked = nodes[last["for"]]["data"]["text"] if last["for"] in nodes else ""
        result = (last["data"].get("data") or {}).get("result")
        result = result if isinstance(result, dict) else {}
        if result.get("expression"):        # a sum: its own figures, for the next one to go on from
            out.append(Step(last["id"], "calculation", str(result.get("tool") or ""), after={"of": result["expression"], "result": result.get("result")}, asked=asked))
            continue
        rows = tuple(r for r in result.get("records") or () if isinstance(r, dict))
        out.append(Step(last["id"], "query" if rows else "document", str(result.get("tool") or "") if rows else "",
                        rows=rows, asked=asked, found=tuple(dict.fromkeys(_said_by(last, applied)))))
    return out
