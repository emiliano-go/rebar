"""What the step head learns from: chats played step by step. At every point the graph is written out
by the code that writes it when the head is used, and the head must point at the next step and at
where each value of it stands. A value that stands nowhere is no example; one nobody gave is "nothing".
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from organ.graph import state_text, step_head
from organ.graph.turn_graph import TurnGraph


@dataclass
class Did:
    tool: str
    args: dict[str, Any]
    back: Any = None                # what it brought; None: given out together with the next, still waiting
    failed: bool = False
    spans: dict = field(default_factory=dict)       # parameter -> where the message says it, when known
    absent: tuple = ()              # parameters nobody gave
    sums: dict = field(default_factory=dict)        # parameter -> (which sum, first, second), when it is worked out
    together: bool = False          # given out with the next one, before anything came back


@dataclass
class Turn:
    text: str
    steps: list[Did]
    end: str = step_head.FINISH     # or ask, with `lacks`: (tool, parameters)
    lacks: tuple | None = None


class Row(NamedTuple):
    first: str
    second: str
    start: int
    end: int                        # 0, 0: nothing
    kind: str                       # step | end | value | absent


def _node(graph: TurnGraph, turn: int, kind: str, data: dict, for_: str = "", parents: tuple = ()) -> str:
    ident = "n%d" % (len(graph.nodes(live_only=False)) + 1)
    graph.commit("x", [["node", {"id": ident, "kind": kind, "data": data, "for": for_, "parents": list(parents), "turn": turn, "of": "", "was": ident}]])
    return ident


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


def _said(value: Any, text: str) -> tuple[int, int] | None:
    """Where these words stand in the text, whole; the last place, nearest to the asking."""
    shown = str(value).strip()
    if not shown or isinstance(value, (dict, list)):
        return None
    forms = [re.escape(shown)]
    if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer():
        forms.append(re.escape("{:,}".format(int(value))))
        forms.append(re.escape(str(int(value))) + r"(?:\.0+)?")
    for form in forms:
        hits = list(re.finditer(r"(?<![\w.])%s(?![\w]|\.\d)" % form, text, re.I))
        if hits:
            return hits[-1].span()
    return None


def _place(value: Any, state: state_text.StateText, text: str, spec: dict, key: str) -> tuple[int, int] | None:
    """Where the value stands: in the request, else in a step (under a like name first, the newest),
    else in what the parameter says of itself."""
    lo, hi = state.request
    if isinstance(value, bool):
        at = text.rfind(str(value).lower())
        return (at, at + len(str(value))) if at >= len(state.text) else None
    if isinstance(value, list) and value and all(not isinstance(v, (dict, list)) for v in value):
        spots = [_said(v, text[lo:hi]) for v in value]
        if all(spots) and max(s[1] for s in spots) - min(s[0] for s in spots) < 40 + 25 * len(value):
            return min(s[0] for s in spots), max(s[1] for s in spots)
        for i in range(len(state.marks) - len(value) + 1):      # a list of a step, item by item
            run = state.marks[i:i + len(value)]
            if len({(m.node, m.key) for m in run}) == 1 and all(_same(m.value, v) for m, v in zip(run, value)):
                return run[0].start, run[-1].end
        return None
    if (at := _said(value, text[lo:hi])) is not None:
        return at
    like = step_head.wanted(key, "")
    marks = [m for m in state.marks if _same(m.value, value)]
    if marks:
        best = max(marks, key=lambda m: (like(m.key), -m.start))
        return best.start, best.end
    for m in state.marks:               # some words of a long text
        if m.piece and (at := _said(value, text[m.start:m.end])) is not None and len(str(value)) > 2:
            return at[0] + m.start, at[1] + m.start
    if (at := _said(value, text[len(state.text):])) is not None:
        return at[0] + len(state.text), at[1] + len(state.text)
    return None


def between(turns: list[Turn], past: list[Turn], rng: random.Random) -> list[Turn]:
    """The chat with turns of other chats before and in it, as a long chat has them. Nothing comes
    between a question and its answer."""
    if not past or rng.random() < 0.4:
        return turns
    some = lambda: rng.sample(past, min(len(past), rng.choice((1, 2, 3, 5, 8, 13, 21))))
    out = some()
    for i, turn in enumerate(turns):
        out.append(turn)
        if i + 1 < len(turns) and turn.end != step_head.ASK and rng.random() < 0.5:
            out += some()
    return out


def rows(tools: list[dict], turns: list[Turn], rng: random.Random, others: list[dict] = (), past: list[Turn] = ()) -> list[Row]:
    """`tools` with standard schemas. `others`: tools of other chats, offered beside them at times.
    `past`: turns of other chats, put before and between."""
    out: list[Row] = []
    graph = TurnGraph()
    by_name = {t["name"]: t for t in tools}
    own = {id(t) for t in turns}
    for at, turn in enumerate(between(turns, past, rng)):
        request = _node(graph, at, "request", {"text": turn.text, "needs": "", "required": True})
        waiting: list[tuple[str, Did]] = []
        for did in turn.steps:
            if id(turn) in own:
                tool = by_name.get(did.tool)
                if tool is None:
                    return out
                out += _step(graph, tools, did.tool, rng, others)
                out += _values(graph, tool, did, rng)
            call = _node(graph, at, "call", {"tool": did.tool, "args": did.args}, request)
            waiting.append((call, did))
            if did.back is not None and not did.together:
                for ident, one in waiting:
                    if one.back is not None:
                        _node(graph, at, "miss" if one.failed else "evidence", {"value": one.back, "status": "failed" if one.failed else "done"}, request, (ident,))
                waiting = []
        if id(turn) not in own:
            continue
        if turn.end == step_head.ASK and turn.lacks:
            tool, params = turn.lacks
            out += _step(graph, tools, step_head.ASK, rng, others)
            out += _values(graph, by_name[tool], Did(tool, {}, absent=tuple(params)), rng)
        else:
            out += _step(graph, tools, step_head.FINISH, rng, others)
    return out


def missing(graph: TurnGraph, turn: int, request: str, tool: str, params: list[str]) -> None:
    _node(graph, turn, "miss", {"needs": ", ".join(params), "tool": tool, "status": "missing"}, request)


def _step(graph: TurnGraph, tools: list[dict], gold: str, rng: random.Random, others) -> list[Row]:
    offered = list(tools) + rng.sample(list(others), min(len(others), rng.choice((0, 0, 2, 5))))
    offered = list({t["name"]: t for t in offered}.values())
    rng.shuffle(offered)
    cards = {t["name"]: step_head.card(t) for t in offered} | {k: "%s: %s" % (k, v) for k, v in step_head.OPTIONS.items()}
    state = state_text.write(graph)
    out, laid = [], step_head.pages([t["name"] for t in offered], cards)
    ends = [step_head.FINISH, step_head.ASK]
    kind = "end" if gold in ends else "step"
    if len(laid) > 1:       # a page of many: the right one, and at times one without it
        for names in laid:
            if gold in names or rng.random() < 0.3:
                out.append(_page(state.text, names, cards, gold, kind))
        pick = [gold] * (gold not in ends) + rng.sample([n for n in (t["name"] for t in offered) if n != gold], min(4, len(offered) - 1))
        rng.shuffle(pick)
        laid = [pick]
    out.append(_page(state.text, ends + laid[0], cards, gold, kind))
    return out


def _page(text: str, names: list[str], cards: dict, gold: str, kind: str) -> Row:
    laid, at = step_head.page(names, cards)
    start, end = next(((a, b) for a, b, n in at if n == gold), (0, 0))
    return Row(text, laid, start, end, kind)


def _sum(graph: TurnGraph, tool: str, name: str, sums: tuple) -> list[Row]:
    state, (laid, at) = state_text.write(graph), step_head._LAID
    which, *two = sums
    start, end = next((a, b) for a, b, n in at if n == which)
    base = len(state.text) + 3
    out = [Row(step_head.how(tool, name), state.text + " | " + laid, base + start, base + end, "sum")]
    for nth, value in zip(("first", "second"), two):
        if (spot := _place(value, state, state.text, {"type": "number"}, "")) is not None:
            out.append(Row(step_head.figure(nth, which, tool, name), state.text, *spot, "figure"))
    return out


def _values(graph: TurnGraph, tool: dict, did: Did, rng: random.Random) -> list[Row]:
    """For each parameter the page its value stands on, and one where it does not."""
    out = []
    for path, spec, must in step_head.slots(tool["parameters"]):
        name, value, known = path[-1], did.args, True
        for key in path:
            known = known and isinstance(value, dict) and key in value
            value = value[key] if known else None
        pages = state_text.pages(graph, wanted=step_head.wanted(name, tool["name"]))
        texts = [step_head.sources(state, name, spec) for state in pages]
        ask = step_head.question(tool["name"], name, spec)
        if known and name in did.sums:
            out += _sum(graph, tool["name"], name, did.sums[name])
            out.append(Row(ask, rng.choice(texts), 0, 0, "absent"))
        elif known:
            span = did.spans.get(name)
            spots = [span if span and texts[0][span[0]:span[1]].strip() else _place(value, state, text, spec, name) for state, text in zip(pages, texts)]
            here = [i for i, at in enumerate(spots) if at is not None]
            if here:
                out.append(Row(ask, texts[here[0]], *spots[here[0]], "value"))
                gone = [i for i in range(len(pages)) if i < here[0] or i not in here]
                if gone:
                    out.append(Row(ask, texts[rng.choice(gone)], 0, 0, "absent"))
        elif path[0] in did.absent or not must:
            if must and spec.get("type") in ("integer", "number"):
                out.append(Row(step_head.how(tool["name"], name), state_text.write(graph).text + " | " + step_head._LAID[0], 0, 0, "sum"))
            out.append(Row(ask, rng.choice(texts), 0, 0, "absent"))
    return out
