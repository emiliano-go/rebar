"""The next step of a request that brings tools, read off the loop graph and nothing else.

One small encoder that only points. Which step: the tools stand side by side after the graph's text,
with "finish" and "ask", and it points at one. With what: for each parameter it points into the same
text, at the person's words, at a value an earlier step gave, or at the parameter's own description.
A value pointed at in a step is that step's value itself; its node goes along. Nothing is written by
the head, and a pointer at nothing means nothing.

Then code: a step that lacks a value is put on the graph as missing and the graph is read again, so
the next step can be the one that finds it; when none does, the person is asked. Steps that need no
result of one another are given out together. Proven in proofs/RebarStep.lean, tied by
tests/test_step_head.py.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from organ.graph import chat_graph, state_text
from organ.graph.state_text import StateText
from organ.graph.turn_graph import TurnGraph

FOLDER = Path(__file__).resolve().parents[2] / "models_rust_new" / "step"
LENGTH = 512            # tokens the head reads at once; nothing is cut to fit, it is read in more pieces
FINISH, ASK = "finish", "ask"
OPTIONS = {FINISH: "the request is done, or no tool here is for it", ASK: "something is missing that only the person can say"}
PAGE = 750              # characters of tools side by side
WORDS = 30              # tokens of one value
TOGETHER = 4            # further pages read at once
MOST = 8                # steps given out in one reply


class Step(NamedTuple):
    tool: str
    args: dict[str, Any]
    origins: dict[str, str]         # parameter -> the node its value stands in; the person's words have none


class Outcome(NamedTuple):
    steps: list[Step]
    end: str                        # finish | ask | wait (for the results of these steps)
    lacks: tuple[str, tuple[str, ...]] | None = None        # (tool, parameters) the person is asked for


# ---- the texts, the same in training and here

def card(tool: dict) -> str:
    schema = tool.get("parameters") or {}
    needs = ", ".join(n.replace("_", " ") for n in schema.get("required") or ())
    about = " ".join(str(tool.get("description") or "").split())
    return "%s: %s%s" % (tool["name"], about[:110].rsplit(" ", 1)[0] if len(about) > 110 else about, " (needs %s)" % needs if needs else "")


def page(names: list[str], cards: dict[str, str]) -> tuple[str, list[tuple[int, int, str]]]:
    """The options side by side, and where each one's name stands."""
    text, at = "", []
    for name in names:
        text += " | " if text else ""
        at.append((len(text), len(text) + len(name), name))
        text += cards[name]
    return text, at


def pages(names: list[str], cards: dict[str, str]) -> list[list[str]]:
    out: list[list[str]] = [[]]
    for name in names:
        if out[-1] and sum(len(cards[n]) + 3 for n in out[-1]) + len(cards[name]) > PAGE:
            out.append([])
        out[-1].append(name)
    return out


def question(tool: str, name: str, spec: dict) -> str:
    kind = spec.get("type", "string")
    if kind == "array":
        kind = "list of " + str((spec.get("items") or {}).get("type", "string"))
    return "%s of %s (%s)" % (name.replace("_", " "), tool.replace("_", " "), kind)


def sources(state: StateText, name: str, spec: dict) -> str:
    """The graph's text, then what the parameter says of itself."""
    about = " ".join(str(spec.get("description") or "").split())[:220]
    choices = spec.get("enum") or ([True, False] if spec.get("type") == "boolean" else [])
    return "%s | %s: %s%s" % (state.text, name.replace("_", " "), about, " choices: " + ", ".join(str(c).lower() if isinstance(c, bool) else str(c) for c in choices) if choices else "")


# ---- the head

class StepHead:
    def __init__(self, folder: Path = FOLDER) -> None:
        from model.rust_encoder import Encoder
        self.net = Encoder(folder, LENGTH)
        self.net.tokenizer.no_truncation()

    def point(self, firsts: list[str], seconds: list[str]) -> list[tuple[int, int, float]]:
        """For each pair the characters of the second text it points at, (0, 0) for nothing, and by
        how much that beats pointing at nothing."""
        encoded = [self.net.tokenizer.encode(a, b) for a, b in zip(firsts, seconds)]
        out = []
        for e, states in zip(encoded, self.net.states(encoded)):
            logits = self.net.layer("span", states)
            inside = np.array([s == 1 for s in e.sequence_ids])
            start = np.where(inside, logits[:, 0], -1e4)
            first = int(start.argmax())
            by = float(start[first] - logits[0, 0])
            if by <= 0:
                out.append((0, 0, by))
                continue
            last = first + int(np.where(inside, logits[:, 1], -1e4)[first:first + WORDS].argmax())
            out.append((e.offsets[first][0], e.offsets[last][1], by))
        return out

    def fits(self, pairs: list[tuple[str, str]]) -> bool:
        return all(len(self.net.tokenizer.encode(a, b).ids) <= LENGTH for a, b in pairs)

    def read(self, graph: TurnGraph, wanted=lambda _key: False, beside: str = "") -> tuple[list[StateText], list[StateText]]:
        """(the first page, once for each window of a long request; the further pages), each small
        enough to be read with `beside`."""
        limit = state_text.LIMIT
        while True:
            asked = state_text.asks(graph)
            read = [state_text.pages(graph, limit, wanted, part) for part in asked]
            first, more = [p[0] for p in read], read[-1][1:]
            if self.fits([(t.text, beside) for t in [*first, *more]]):
                return first, more
            if limit < 300:
                raise ValueError("a line of the graph does not fit beside %d characters" % len(beside))
            limit = int(limit * 0.75)

    def next(self, graph: TurnGraph, tools: list[dict]) -> str:
        """The tool of the next step, or finish or ask. A window that sees nothing to do has no say
        when another sees a step; the person is asked only when no page of the graph helps."""
        first, more = self.read(graph, beside="x " * (PAGE // 4))
        found = [self._next(s, tools) for s in first]
        step = next((f for f in found if f not in (FINISH, ASK)), None)
        if step or ASK not in found:
            return step or FINISH
        for state in more:
            if (got := self._next(state, tools)) not in (FINISH, ASK):
                return got
        return ASK

    def _next(self, state: StateText, tools: list[dict]) -> str:
        cards = {t["name"]: card(t) for t in tools} | {k: "%s: %s" % x for k, x in ((k, (k, v)) for k, v in OPTIONS.items())}
        rounds = pages([t["name"] for t in tools], cards)
        while len(rounds) > 1:              # the best of each page meet on one
            found = self._chosen(state, rounds, cards)
            rounds = pages([n for n in found if n], cards) if any(found) else [[]]
        return self._chosen(state, [[FINISH, ASK, *rounds[0]]], cards)[0] or FINISH

    def _chosen(self, state: StateText, rounds: list[list[str]], cards: dict[str, str]) -> list[str]:
        laid = [page(names, cards) for names in rounds]
        out = []
        for (_, at), (start, end, _by) in zip(laid, self.point([state.text] * len(laid), [text for text, _ in laid])):
            # a name, or any word of its card, is that option
            out.append(next((name for a, _b, name in reversed(at) if a <= start), "") if end else "")
        return out

    def values(self, graph: TurnGraph, tool: dict) -> tuple[dict[str, Any], dict[str, str], list[str]]:
        """(values, where each stood, required ones that stand nowhere). The first page is read for
        all of them together; the further ones only for what is needed and not found yet."""
        found: dict[tuple, tuple] = {}
        parts = slots(tool.get("parameters") or {})
        pages = {}
        for path, spec, _need in parts:
            about = question(tool["name"], path[-1], spec) + sources(StateText(), path[-1], spec)
            pages[path] = self.read(graph, wanted(path[-1], tool["name"]), about)
        ask = [(path, spec, state) for path, spec, _ in parts for state in pages[path][0]]
        at = 0
        while ask:
            texts = [sources(state, path[-1], spec) for path, spec, state in ask]
            best: dict[tuple, tuple] = {}       # of pages read together, the one that is surest
            for (path, spec, state), text, (start, end, by) in zip(ask, texts, self.point([question(tool["name"], p[-1], s) for p, s, _ in ask], texts)):
                got = taken(state, text, start, end, spec) if end else None
                if got is not None and (path not in best or by > best[path][1]):
                    best[path] = (got, by)
            found |= best
            ask = [(path, spec, state) for path, spec, need in parts if need and path not in found for state in pages[path][1][at:at + TOGETHER]]
            at += TOGETHER
        args: dict[str, Any] = {}
        for path, (got, _by) in found.items():
            held = args
            for name in path[:-1]:
                held = held.setdefault(name, {})
            held[path[-1]] = got[0]
        return args, {".".join(p): g[1] for p, (g, _) in found.items() if g[1]}, [".".join(p) for p, _s, need in parts if need and p not in found]


def slots(schema: dict, path: tuple[str, ...] = (), need: bool = True) -> list[tuple[tuple[str, ...], dict, bool]]:
    """What is to be filled in: each parameter, and in one that holds others each of those."""
    out = []
    for name, spec in (schema.get("properties") or {}).items():
        must = need and name in (schema.get("required") or ())
        if spec.get("type") == "object" and spec.get("properties"):
            out += slots(spec, (*path, name), must)
        else:
            out.append(((*path, name), spec, must))
    return out


def wanted(param: str, tool: str) -> Callable[[str], bool]:
    """Could a value under this key be this parameter? It is written out before the rest."""
    names = set(chat_graph.words(param))
    return lambda key: bool(names & set(chat_graph.words(key)))


def taken(state: StateText, text: str, start: int, end: int, spec: dict) -> tuple[Any, str] | None:
    """The value these characters stand for, in the parameter's type, and its node; None when it does
    not fit. Inside a step it is the step's own value, not the piece of it that was pointed at."""
    from organ.graph.words_value import convert

    mark = state.at(start, end) if start < len(state.text) else None
    if mark is not None and spec.get("type") == "array":
        inner = {k: v for k, v in (spec.get("items") or {"type": "string"}).items()}
        got = [convert(str(m.value), inner) for m in state.all(start, end) if m.node == mark.node and m.key == mark.key]
        if len(got) > 1:
            return ([v for _, v in got], mark.node) if all(ok for ok, _ in got) else None
    if mark is not None and mark.piece and not (start <= mark.start and mark.end <= end):
        fits, value = convert(text[max(start, mark.start):min(end, mark.end)], spec)      # words of a long text
        return (dated(value, spec), mark.node) if fits else None
    if mark is not None:
        value = mark.value
        if isinstance(value, bool):
            return (value, mark.node) if spec.get("type") in ("boolean", None) else None
        if isinstance(value, (int, float)) and spec.get("type") in ("integer", "number") and not (spec["type"] == "integer" and value != int(value)):
            return value, mark.node
        fits, value = convert(str(value), spec)
        return (dated(value, spec), mark.node) if fits else None
    words = text[start:end]
    if start >= len(state.text) and spec.get("type") == "boolean":
        return ({"true": True, "false": False}[words.strip().lower()], "") if words.strip().lower() in ("true", "false") else None
    fits, value = convert(words, spec)
    return (dated(value, spec), "") if fits else None


_DATE_FORM = re.compile(r"(?:yyyy|mm|dd)[-/.](?:yyyy|mm|dd)[-/.](?:yyyy|mm|dd)", re.I)


def dated(value: Any, spec: dict) -> Any:
    """A day said in words, in the form the parameter asks for."""
    form = _DATE_FORM.search(str(spec.get("description") or "") + " " + str(spec.get("format") or ""))
    if not isinstance(value, str) or not (form or spec.get("format") == "date"):
        return value
    import datetime

    from core_py.argument_reconcile import format_date, parse_dates
    days = parse_dates(value)
    if len(days) != 1:
        return value
    return format_date(datetime.date(days[0]["y"], days[0]["m"], days[0]["d"]), form.group() if form else "yyyy-mm-dd")


@lru_cache(maxsize=1)
def model() -> StepHead:
    return StepHead()


# ---- the rounds

def plan(graph: TurnGraph, tools: list[dict], head: Any = None, seen: Callable[[str, str], None] = lambda what, why: None) -> Outcome:
    """The steps to give out now. `graph`: the chat with the request in hand as its last turn; it is
    not changed. Every round reads the graph with what the rounds before added to it."""
    head = head or model()
    graph = TurnGraph(graph.commits)
    now = max(n["turn"] for n in graph.nodes().values())
    request = [i for i, n in graph.requests().items() if n["turn"] == now][-1]
    by_name = {t["name"]: t for t in tools}
    steps: list[Step] = []
    looked: set[str] = set()                # tools already found lacking: once each
    while len(steps) < MOST:
        name = head.next(graph, tools)
        seen("step", name)
        if name in (FINISH, ASK):
            return Outcome(steps, "wait" if steps else name)
        args, origins, lacks = head.values(graph, by_name[name])
        if lacks:
            seen("lacks", "%s: %s" % (name, ", ".join(lacks)))
            if steps:                       # the steps given out may bring it
                return Outcome(steps, "wait")
            if name in looked:
                return Outcome([], ASK, (name, tuple(lacks)))
            looked.add(name)
            _put(graph, now, request, "miss", {"needs": ", ".join(x.replace(".", " ") for x in lacks), "tool": name, "status": "missing"})
            continue
        if _done(graph, now, name, args):   # the same again would change nothing
            return Outcome(steps, "wait" if steps else FINISH)
        steps.append(Step(name, args, origins))
        _put(graph, now, request, "call", {"tool": name, "args": args})
    return Outcome(steps, "wait")


def _put(graph: TurnGraph, turn: int, request: str, kind: str, data: dict) -> None:
    ident = "n%d" % (len(graph.nodes(live_only=False)) + 1)
    graph.commit("step", [["node", {"id": ident, "kind": kind, "data": data, "for": request, "parents": [], "turn": turn, "of": "", "was": ident}]])


def _done(graph: TurnGraph, turn: int, tool: str, args: dict) -> bool:
    """Was this very step taken for this request? One that failed may be taken again once another worked."""
    nodes = [n for n in graph.nodes().values() if n["turn"] == turn]
    failed = {n["parents"][0]: i for i, n in enumerate(nodes) if n["kind"] == "miss" and n["parents"]}
    worked = [i for i, n in enumerate(nodes) if n["kind"] == "evidence" and n["parents"]]
    return any(n["kind"] == "call" and n["data"]["tool"] == tool and n["data"]["args"] == args
               and not (n["id"] in failed and any(i > failed[n["id"]] for i in worked)) for n in nodes)
