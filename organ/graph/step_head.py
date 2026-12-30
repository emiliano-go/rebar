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
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from organ.graph import chat_graph, links, state_text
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
FAULTS = 5              # proposals the check may send back in one reply; then nothing is done on a guess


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


DONE = "nothing is left to do"


def proposal(tool: str, args: dict[str, Any]) -> tuple[str, list[tuple[int, int, tuple[str, ...]]]]:
    """A step as the head reads it back before it is taken, and where each part stands: () is the
    tool, a path is that parameter's value. Finishing is read back too."""
    if tool == FINISH:
        return DONE, [(0, len(DONE), ())]
    text, at = tool, [(0, len(tool), ())]
    for path, value in _values_of(args):
        text += (" with " if len(at) == 1 else ", ") + path[-1].replace("_", " ") + " "
        shown = " ".join((", ".join(map(str, value)) if isinstance(value, list) else str(value)).split())[:160] or "nothing"
        at.append((len(text), len(text) + len(shown), path))
        text += shown
    return text, at


def _values_of(args: dict, path: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], Any]]:
    out = []
    for name, value in args.items():
        out += _values_of(value, (*path, name)) if isinstance(value, dict) and value else [((*path, name), value)]
    return out


CHECK = "what is wrong in this step"
LINK = "which earlier turn does this go back to"


def link_question(request: str, found: list[tuple[int, str]]) -> str:
    return "%s: %s%s" % (LINK, request, " | already: " + "; ".join(c[:40] for _t, c in found) if found else "")


def links_page(shown: list[tuple[int, str]]) -> tuple[str, list[tuple[int, int, int]]]:
    text, at = "", []
    for turn, said in shown:
        text += " | " if text else ""
        at.append((len(text), len(text) + len(said), turn))
        text += said
    return text, at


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

    def point(self, firsts: list[str], seconds: list[str], barred: list[list[tuple[int, int]]] | None = None) -> list[tuple[int, int, float]]:
        """For each pair the characters of the second text it points at, (0, 0) for nothing, and by
        how much that beats pointing at nothing. `barred`: places a check already refused."""
        encoded = [self.net.tokenizer.encode(a, b) for a, b in zip(firsts, seconds)]
        out = []
        for at, (e, states) in enumerate(zip(encoded, self.net.states(encoded))):
            logits = self.net.layer("span", states)
            off = barred[at] if barred else ()
            inside = np.array([s == 1 and not any(a < y and x < b for a, b in off) for s, (x, y) in zip(e.sequence_ids, e.offsets)])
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

    def read(self, graph: TurnGraph, wanted=lambda _key: False, beside: str = "") -> list[StateText]:
        """The first page, once for each window of a long request, small enough to be read with `beside`."""
        limit = state_text.LIMIT
        while True:
            first = [state_text.pages(graph, limit, wanted, part)[0] for part in state_text.asks(graph)]
            if self.fits([(t.text, beside) for t in first]):
                return first
            limit = self._less(limit, beside)

    def further(self, graph: TurnGraph, wanted=lambda _key: False, beside: str = "", first: StateText | None = None) -> list[StateText]:
        """The pages after `first`; all of them when only smaller ones can be read."""
        limit = state_text.LIMIT
        while True:
            pages = state_text.pages(graph, limit, wanted, state_text.asks(graph)[-1])
            if self.fits([(t.text, beside) for t in pages]):
                return pages[1:] if first and pages[0].text == first.text else pages
            limit = self._less(limit, beside)

    @staticmethod
    def _less(limit: int, beside: str) -> int:
        if limit < 300:
            raise ValueError("a line of the graph does not fit beside %d characters" % len(beside))
        return int(limit * 0.75)

    def link(self, request: str, pages: list[list[tuple[int, str]]]) -> set[int]:
        """The earlier turns the request hangs on. Every page is read; what is found on more than one
        is laid side by side and read once more, so that the turns are weighed against each other."""
        found = set().union(*self._links(request, pages))
        if len(found) > 1 and len(pages) > 1:
            best = [c for p in pages for c in p if c[0] in found]
            return set().union(*self._links(request, links.pages(best))) or found
        return found

    def _links(self, request: str, pages: list[list[tuple[int, str]]]) -> list[set[int]]:
        """What each page is pointed at for: one turn after the other, those found said, until nothing."""
        todo = [(part, page, []) for part in state_text.windows(request) for page in pages]
        out: list[set[int]] = []
        while todo:
            asked = [(link_question(part, found), *links_page([c for c in page if c[0] not in [t for t, _ in found]])) for part, page, found in todo]
            small = []
            for job, (ask, text, _at) in zip(todo, asked):
                if self.fits([(ask, text)]):
                    small.append(job)
                elif len(job[1]) > 1:       # too much at once: the page in two
                    half = len(job[1]) // 2
                    small += [(job[0], job[1][:half], list(job[2])), (job[0], job[1][half:], list(job[2]))]
                else:
                    raise ValueError("one card does not fit beside the request")
            if len(small) != len(todo):
                todo = small
                continue
            left = []
            for (part, page, found), (_ask, text, at), (start, end, _by) in zip(todo, asked, self.point([a for a, _, _ in asked], [t for _, t, _ in asked])):
                if end:
                    turn = next(x for x in reversed(at) if x[0] <= start)[2]
                    found.append((turn, next(c for t, c in page if t == turn)))
                if end and any(t not in [f for f, _ in found] for t, _ in page):
                    left.append((part, page, found))
                else:
                    out.append({t for t, _ in found})
            todo = left
        return out

    def check(self, graph: TurnGraph, tool: str, args: dict[str, Any]) -> tuple[str, ...] | None:
        """The step read back against the graph: None when it stands, else the part that is wrong,
        () for the step itself or the path of a value. One window that sees a fault is enough."""
        text, at = proposal(tool, args)
        beside = CHECK + ": " + text
        lead = len(beside) - len(text)
        for state in self.read(graph, beside=beside):
            start, end, _by = self.point([state.text], [beside])[0]
            if end:
                return next((path for a, _b, path in reversed(at) if a <= max(start - lead, 0)), ())
        return None

    def next(self, graph: TurnGraph, tools: list[dict], refused: frozenset = frozenset()) -> str:
        """The tool of the next step, or finish or ask. A window that sees nothing to do has no say
        when another sees a step; the person is asked only when no page of the graph helps."""
        beside = "x " * (PAGE // 4)
        first = self.read(graph, beside=beside)
        found = [self._next(s, tools, refused) for s in first]
        step = next((f for f in found if f not in (FINISH, ASK)), None)
        if step or ASK not in found:
            return step or FINISH
        for state in self.further(graph, beside=beside, first=first[-1]):
            if (got := self._next(state, tools, refused)) not in (FINISH, ASK):
                return got
        return ASK

    def _next(self, state: StateText, tools: list[dict], refused: frozenset) -> str:
        tools = [t for t in tools if t["name"] not in refused]
        ends = [e for e in (FINISH, ASK) if e not in refused]
        cards = {t["name"]: card(t) for t in tools} | {k: "%s: %s" % x for k, x in ((k, (k, v)) for k, v in OPTIONS.items())}
        rounds = pages([t["name"] for t in tools], cards)
        while len(rounds) > 1:              # the best of each page meet on one
            found = self._chosen(state, rounds, cards)
            rounds = pages([n for n in found if n], cards) if any(found) else [[]]
        return self._chosen(state, [[*ends, *rounds[0]]], cards)[0] or ends[0]

    def _chosen(self, state: StateText, rounds: list[list[str]], cards: dict[str, str]) -> list[str]:
        laid = [page(names, cards) for names in rounds]
        out = []
        for (_, at), (start, end, _by) in zip(laid, self.point([state.text] * len(laid), [text for text, _ in laid])):
            # a name, or any word of its card, is that option
            out.append(next((name for a, _b, name in reversed(at) if a <= start), "") if end else "")
        return out

    def values(self, graph: TurnGraph, tool: dict, refused: dict[tuple, list] | None = None) -> tuple[dict[str, Any], dict[str, str], list[str]]:
        """(values, where each stood, required ones that stand nowhere). The first page is read for
        all of them together; the further ones only for what is needed and not found yet."""
        found: dict[tuple, tuple] = {}
        parts = slots(tool.get("parameters") or {})
        how = {path: (wanted(path[-1], tool["name"]), question(tool["name"], path[-1], spec) + sources(StateText(), path[-1], spec)) for path, spec, _ in parts}
        pages = {path: self.read(graph, *how[path]) for path in how}
        ask = [(path, spec, state) for path, spec, _ in parts for state in pages[path]]
        at = -TOGETHER
        while ask:
            texts = [sources(state, path[-1], spec) for path, spec, state in ask]
            best: dict[tuple, tuple] = {}       # of pages read together, the one that is surest
            off = [_places(state, text, (refused or {}).get(path, ())) for (path, _s, state), text in zip(ask, texts)]
            for (path, spec, state), text, (start, end, by) in zip(ask, texts, self.point([question(tool["name"], p[-1], s) for p, s, _ in ask], texts, off)):
                got = taken(state, text, start, end, spec) if end else None
                if got is not None and got[0] in (refused or {}).get(path, ()):
                    got = None
                if got is not None and (path not in best or by > best[path][1]):
                    best[path] = (got, by)
            found |= best
            lost = [(path, spec) for path, spec, need in parts if need and path not in found]
            if at < 0:
                pages = {path: self.further(graph, *how[path], first=pages[path][-1]) for path, _ in lost}
            at += TOGETHER
            ask = [(path, spec, state) for path, spec in lost for state in pages[path][at:at + TOGETHER]]
        for path, spec, need in parts:          # a number that stands nowhere may follow from two that do
            if need and path not in found and spec.get("type") in ("integer", "number"):
                if (got := self.worked_out(graph, tool["name"], path[-1], spec)) is not None:
                    found[path] = (got, 0.0)
            # a text of a stated form that is not in it: its pieces may stand apart
            if (need or path in found) and spec.get("type") == "string" and form(spec) and not (path in found and in_form(form(spec), found[path][0][0])):
                if (got := self.put_together(graph, tool["name"], spec)) is not None:
                    found[path] = (got, 0.0)
        args: dict[str, Any] = {}
        for path, (got, _by) in found.items():
            held = args
            for name in path[:-1]:
                held = held.setdefault(name, {})
            held[path[-1]] = got[0]
        return args, {".".join(p): g[1] for p, (g, _) in found.items() if g[1]}, [".".join(p) for p, _s, need in parts if need and p not in found]


    def worked_out(self, graph: TurnGraph, tool: str, name: str, spec: dict) -> tuple[Any, str] | None:
        """The head says which sum, and points at its two numbers; code works it out."""
        laid, at = _LAID
        for state in self.read(graph, beside=laid + how(tool, name)):
            start, end, _ = self.point([how(tool, name)], [state.text + " | " + laid])[0]
            start -= len(state.text) + 3
            sum_ = next((n for a, _b, n in reversed(at) if a <= start), None) if end and start >= 0 else None
            if sum_ is None:
                continue
            two = [taken(state, state.text, a, b, {"type": "number"}) if b else None
                   for a, b, _ in self.point([figure(nth, sum_, tool, name) for nth in ("first", "second")], [state.text] * 2)]
            value = work(sum_, two[0][0], two[1][0]) if all(two) else None
            if value is not None and not (spec.get("type") == "integer" and value != int(value)):
                return value, together(two[0][1], two[1][1])
        return None

    def put_together(self, graph: TurnGraph, tool: str, spec: dict) -> tuple[str, str] | None:
        """A text whose description gives its form, "<owner>/<name>": the head points at each piece,
        which may stand in different steps, and code sets them in that form. All of them, or none."""
        pieces = form(spec)
        if not pieces:
            return None
        found: dict[str, tuple[str, str]] = {}
        for name in dict.fromkeys(text for text, is_place in pieces if is_place):
            about = {"type": "string"}
            for state in self.read(graph, wanted(name, tool), question(tool, name, about) + sources(StateText(), name, about)):
                text = sources(state, name, about)
                start, end, _ = self.point([question(tool, name, about)], [text])[0]
                if end and (got := taken(state, text, start, end, about)) is not None:
                    found[name] = got
                    break
        made = joined(pieces, {k: str(v[0]) for k, v in found.items()})
        return None if made is None else (made, together(*(v[1] for v in found.values())))


SUMS = {
    "sum": "both numbers added", "difference": "the second taken from the first", "product": "one times the other",
    "share": "the first divided by the second", "middle": "the average of both"}
_LAID = page(list(SUMS), {k: "%s: %s" % (k, v) for k, v in SUMS.items()})


def how(tool: str, name: str) -> str:
    return "how is %s of %s worked out" % (name.replace("_", " "), tool.replace("_", " "))


def figure(nth: str, sum_: str, tool: str, name: str) -> str:
    return "%s number of the %s for %s of %s" % (nth, sum_, name.replace("_", " "), tool.replace("_", " "))


def exact(sum_: str, x: Fraction, y: Fraction) -> Fraction | None:
    """proofs/RebarWorked.lean"""
    if sum_ == "share":
        return x / y if y else None
    return {"sum": x + y, "difference": x - y, "product": x * y, "middle": (x + y) / 2}[sum_]


def work(sum_: str, a: Any, b: Any) -> int | float | None:
    """Exactly, on the numbers as they are written."""
    got = exact(sum_, Fraction(str(a)), Fraction(str(b)))
    return None if got is None else int(got) if got.denominator == 1 else float(got)


def together(*nodes: str) -> str:
    """The nodes a made value came from; the person's words have none."""
    return "+".join(dict.fromkeys(n for n in nodes if n))


_MARKED = re.compile(r"(?:[<{][A-Za-z][\w -]*[>}][^\w<{]{0,3}){2,}")
_PLACE = re.compile(r"[<{]([A-Za-z][\w -]*)[>}]")


def form(spec: dict) -> list[tuple[str, bool]]:
    """The form a description gives with its places marked, "<owner>/<name>" or "{street}, {town}", as
    (text, is it a place). Empty when it gives none; a form shown only by an example is not read."""
    said = _MARKED.search(str(spec.get("description") or ""))
    if not said:
        return []
    text = said[0][:max(m.end() for m in _PLACE.finditer(said[0]))]
    parts = _PLACE.split(text)
    return [(part, i % 2 == 1) for i, part in enumerate(parts) if part]


def in_form(pieces: list[tuple[str, bool]], value: Any) -> bool:
    return re.fullmatch("".join("(.+?)" if place else re.escape(text) for text, place in pieces), str(value)) is not None


def joined(pieces: list[tuple[str, bool]], values: dict[str, str]) -> str | None:
    """The form with every place filled; None when one is not. proofs/RebarWorked.lean"""
    if any(place and text not in values for text, place in pieces):
        return None
    return "".join(values[text] if place else text for text, place in pieces)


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


def _places(state: StateText, text: str, values: Any) -> list[tuple[int, int]]:
    """Where refused values stand, in a step or in the words."""
    out = [(m.start, m.end) for m in state.marks if any(m.value == v for v in values)]
    for v in values:
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            out += [m.span() for m in re.finditer(r"(?<!\w)%s(?!\w)" % re.escape(str(v)), text)]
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
    not changed. Every round reads the turns the request hangs on (links.py) with what the rounds
    before added; the whole chat is read only when something is found nowhere in those."""
    head = head or model()
    nodes = graph.nodes()
    now = max(n["turn"] for n in nodes.values())
    request = [i for i, n in nodes.items() if n["kind"] == "request" and n["turn"] == now][-1]
    near = links.linked(graph, tools, head.link)
    read = links.view(graph, near)
    more = len({n["turn"] for n in nodes.values()}) > len(near) + 1
    added: list[tuple[str, dict]] = []      # what the rounds put on the graph

    def put(kind: str, data: dict) -> None:
        added.append((kind, data))
        _put(read, now, request, kind, data)

    def whole() -> TurnGraph:
        out = TurnGraph(graph.commits)
        for kind, data in added:
            _put(out, now, request, kind, data)
        return out

    by_name = {t["name"]: t for t in tools}
    steps: list[Step] = []
    looked: set[str] = set()                # tools already found lacking: once each
    refused: set[str] = set()               # what the check sent back, for the step in hand
    values: dict[str, dict[tuple, list]] = {}
    faults = 0

    def stands(name: str, args: dict) -> bool:
        """Read back before it is taken. What is wrong is not proposed again."""
        fault = head.check(read, name, args)
        if fault is None:
            return True
        seen("check", "%s: %s" % (name, ".".join(fault) or "not this step"))
        if fault:
            held = args
            for key in fault:
                held = held[key]
            values.setdefault(name, {}).setdefault(fault, []).append(held)
        else:
            refused.add(name)
        return False

    while len(steps) < MOST:
        name = head.next(read, tools, frozenset(refused))
        if name == ASK and more:            # nobody is asked for what an earlier turn may hold
            name = head.next(whole(), tools, frozenset(refused))
        seen("step", name)
        if name == ASK:
            return Outcome(steps, "wait" if steps else ASK)
        if name == FINISH:
            if stands(FINISH, {}):
                return Outcome(steps, "wait" if steps else FINISH)
            if (faults := faults + 1) > FAULTS:
                return Outcome(steps, "wait" if steps else ASK)
            continue
        args, origins, lacks = head.values(read, by_name[name], values.get(name))
        if lacks and more:
            args, origins, lacks = head.values(whole(), by_name[name], values.get(name))
        if lacks:
            seen("lacks", "%s: %s" % (name, ", ".join(lacks)))
            if steps:                       # the steps given out may bring it
                return Outcome(steps, "wait")
            if name in looked:
                return Outcome([], ASK, (name, tuple(lacks)))
            looked.add(name)
            put("miss", {"needs": ", ".join(x.replace(".", " ") for x in lacks), "tool": name, "status": "missing"})
            continue
        if _done(read, now, name, args):    # the same again would change nothing
            return Outcome(steps, "wait" if steps else FINISH)
        if not stands(name, args):          # still unsure after this many rounds: a person decides
            if (faults := faults + 1) > FAULTS:
                return Outcome(steps, "wait" if steps else ASK)
            continue
        refused.clear()
        values.clear()
        steps.append(Step(name, args, origins))
        put("call", {"tool": name, "args": args})
    return Outcome(steps, "wait")


def _put(graph: TurnGraph, turn: int, request: str, kind: str, data: dict) -> None:
    ident = "s%d" % (len(graph.nodes(live_only=False)) + 1)
    graph.commit("step", [["node", {"id": ident, "kind": kind, "data": data, "for": request, "parents": [], "turn": turn, "of": "", "was": ident}]])


def _done(graph: TurnGraph, turn: int, tool: str, args: dict) -> bool:
    """Was this very step taken for this request? One that failed may be taken again once another worked."""
    nodes = [n for n in graph.nodes().values() if n["turn"] == turn]
    failed = {n["parents"][0]: i for i, n in enumerate(nodes) if n["kind"] == "miss" and n["parents"]}
    worked = [i for i, n in enumerate(nodes) if n["kind"] == "evidence" and n["parents"]]
    return any(n["kind"] == "call" and n["data"]["tool"] == tool and n["data"]["args"] == args
               and not (n["id"] in failed and any(i > failed[n["id"]] for i in worked)) for n in nodes)
