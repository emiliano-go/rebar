"""What the step head learns from: chats played step by step. At every point the graph is written out
by the code that writes it when the head is used, and the head must point at the next step and at
where each value of it stands. A value that stands nowhere is no example; one nobody gave is "nothing".
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from organ.graph import links, state_text, step_head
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
    back: tuple | None = None       # the turns of its own chat it goes back to; None: read off the values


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


_SMALL = frozenset("a an the my your his her their our this that these those it its i we you me us is are was were be been to of in on at for from with by and or so but can could would will please want need like do does did have has had get got how what which when where who why much many any some all one ones other same again too also now then just out up off back not no yes".split())


def _words(value: Any) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(value).lower()) if len(w) > 2} - _SMALL


def goes_back(turns: list[Turn], at: int) -> set[int]:
    """The earlier turns of its chat a turn hangs on: those said to, or the latest that holds each
    value it needs and does not say itself."""
    turn = turns[at]
    if turn.back is not None:
        return set(turn.back)
    out: set[int] = set()
    fresh: list = []
    for did in turn.steps:
        for value in _flat(did.args):
            if _said(value, turn.text) or any(_same(value, v) for v in fresh):
                continue
            out |= set([i for i in range(at) if any(_same(value, v) for d in turns[i].steps for v in _flat([d.args, d.back]))][-1:])
        fresh += _flat(did.back)
    return out


def _flat(value: Any) -> list:
    if isinstance(value, dict):
        return [x for v in value.values() for x in _flat(v)]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _flat(v)]
    return [] if value is None else [value]


def names_it(turns: list[Turn], at: int) -> bool:
    """Does the turn say in words what it goes back to? If it only points, nothing may stand between."""
    back = goes_back(turns, at)
    return all(_words(turns[at].text) & (_words(_flat([[d.args, d.back] for d in turns[i].steps])) | _words(turns[i].text)) for i in back)


def between(turns: list[Turn], past: list[Turn], rng: random.Random) -> list[Turn]:
    """The chat with turns of other chats before and in it, as a long chat has them. Nothing comes
    between a question and its answer, nor between "it" and what it means."""
    if not past or rng.random() < 0.3:
        return turns
    some = lambda: rng.sample(past, min(len(past), rng.choice((1, 2, 3, 5, 8, 13, 21, 34))))
    out = some()
    for i, turn in enumerate(turns):
        out.append(turn)
        if i + 1 < len(turns) and turn.end != step_head.ASK and names_it(turns, i + 1) and rng.random() < 0.5:
            out += some()
    return out


def rows(tools: list[dict], turns: list[Turn], rng: random.Random, others: list[dict] = (), past: list[Turn] = ()) -> list[Row]:
    """`tools` with standard schemas. `others`: tools of other chats, offered beside them at times.
    `past`: turns of other chats, put before and between."""
    out: list[Row] = []
    graph = TurnGraph()
    by_name = {t["name"]: t for t in tools}
    played = between(turns, past, rng)
    place = {id(t): i for i, t in enumerate(played)}
    for at, turn in enumerate(played):
        request = _node(graph, at, "request", {"text": turn.text, "needs": "", "required": True})
        own = next((i for i, t in enumerate(turns) if t is turn), None)
        near: set[int] = set()
        if own is not None:
            gold = {place[id(turns[i])] for i in goes_back(turns, own)}
            found, near = _links(graph, tools, gold, rng)
            if gold or own == 0 or turn.back is not None:   # else no value shows a link, and there may be one
                out += found
            if at and rng.random() < 0.3:       # the link may bring one too many
                near = near | {rng.randrange(at)}
        waiting: list[tuple[str, Did]] = []
        for nth, did in enumerate(turn.steps):
            if own is not None:
                tool = by_name.get(did.tool)
                if tool is None:
                    return out
                read = links.view(graph, near)
                out += _step(read, tools, did.tool, rng, others)
                if (then := _later(turn, nth, by_name)) and rng.random() < 0.7:     # as the loop has it: the step that lacks something was tried
                    lacking = links.view(graph, near)
                    missing(lacking, at, request, *then)
                    out += _step(lacking, tools, did.tool, rng, others)
                out += _values(read, tool, did, rng)
                out += _checks(read, tools, turn, nth, rng)
            call = _node(graph, at, "call", {"tool": did.tool, "args": did.args}, request)
            waiting.append((call, did))
            if did.back is not None and not did.together:
                for ident, one in waiting:
                    if one.back is not None:
                        _node(graph, at, "miss" if one.failed else "evidence", {"value": one.back, "status": "failed" if one.failed else "done"}, request, (ident,))
                waiting = []
        if own is None:
            continue
        read = links.view(graph, near)
        if turn.end == step_head.ASK and turn.lacks:
            tool, params = turn.lacks
            out += _step(read, tools, step_head.ASK, rng, others)
            out += _values(read, by_name[tool], Did(tool, {}, absent=tuple(params)), rng)
            missing(read, at, request, tool, list(params))
            out += _step(read, tools, step_head.ASK, rng, others)
        else:
            out += _step(read, tools, step_head.FINISH, rng, others)
            out += _checks(read, tools, turn, len(turn.steps), rng)
    return out


def missing(graph: TurnGraph, turn: int, request: str, tool: str, params: list[str]) -> None:
    _node(graph, turn, "miss", {"needs": ", ".join(p.replace("_", " ") for p in params), "tool": tool, "status": "missing"}, request)


def _later(turn: Turn, nth: int, by_name: dict) -> tuple[str, list[str]] | None:
    """A later step of the turn that waits for what this one brings, and the parameters it lacks."""
    brings = _flat(turn.steps[nth].back)
    for did in turn.steps[nth + 1:]:
        need = (by_name.get(did.tool) or {}).get("parameters", {}).get("required") or ()
        lack = [k for k, v in did.args.items() if k in need and not _said(v, turn.text) and any(_same(v, b) for b in brings)]
        if lack:
            return did.tool, lack
    return None


def _links(graph: TurnGraph, tools: list[dict], gold: set[int], rng: random.Random) -> tuple[list[Row], set[int]]:
    """Which turns the request goes back to, read one after the other off the short list."""
    out: list[Row] = []

    def page(request: str, shown: list[tuple[int, str]]) -> None:
        want = [t for t in dict.fromkeys(t for t, _ in reversed(shown)) if t in gold]
        for n in range(len(want) + 1):
            said = [(t, next(c for u, c in shown if u == t)) for t in want[:n]]
            text, at = step_head.links_page([x for x in shown if x[0] not in want[:n]])
            places = [(a, b) for a, b, t in at if n < len(want) and t == want[n]]
            if text:
                out.append(Row(step_head.link_question(request, said), text, *(max(places, key=lambda p: tells(request, text[p[0]:p[1]])) if places else (0, 0)), "link" if places else "nolink"))

    def tells(request: str, card: str) -> int:
        """Of the cards of one turn the one that shows what the request says of it."""
        return len(_words(request) & _words(card))

    def point(request: str, pages: list[list[tuple[int, str]]]) -> set[int]:
        for shown in pages:
            page(request, shown)
        if len(pages) > 1:                  # what several pages gave, side by side; one of them may be wrong
            most = [t for p in pages for t in dict.fromkeys(t for t, _ in p)]
            near = gold | set(rng.sample(most, min(len(most), rng.randint(1, 3))))
            for shown in links.pages([c for p in pages for c in p if c[0] in near]):
                page(request, shown)
        return {t for p in pages for t, _ in p if t in gold}
    return out, links.linked(graph, tools, point)


def _checks(graph: TurnGraph, tools: list[dict], turn: Turn, nth: int, rng: random.Random) -> list[Row]:
    """The step read back: as it is, nothing is wrong; with one part made wrong, that part is."""
    state = state_text.write(graph)

    def row(tool: str, args: dict, wrong: tuple | None) -> Row:
        text, at = step_head.proposal(tool, args)
        lead = step_head.CHECK + ": "
        start, end = next(((a + len(lead), b + len(lead)) for a, b, path in at if path == wrong), (0, 0)) if wrong is not None else (0, 0)
        return Row(state.text, lead + text, start, end, "check" if wrong is None else "fault")
    if nth == len(turn.steps):
        out = [row(step_head.FINISH, {}, None)]
        done = [d for d in turn.steps if not d.failed]
        if done:                            # the same once more
            again = rng.choice(done)
            out.append(row(again.tool, again.args, ()))
        return out
    did = turn.steps[nth]
    out = [row(did.tool, did.args, None)]
    if not (did.failed or any(d.together for d in turn.steps[:nth + 1])):
        out.append(row(step_head.FINISH, {}, ()))
    rest = [d.tool for d in turn.steps[nth:]]
    if others := [t for t in tools if t["name"] not in rest]:       # another tool with what it could be given
        other = rng.choice(others)
        args = {}
        for path, spec, must in step_head.slots(other["parameters"]):
            fits = [v for v in _flat(did.args) + [m.value for m in state.marks] if _of_type(v, spec)]
            if must and fits and len(path) == 1:
                args[path[0]] = rng.choice(fits[:4])
        out.append(row(other["name"], args, ()))
    paths = [(p, v) for p, v in step_head._values_of(did.args) if not isinstance(v, (list, dict, bool))]
    if paths:
        path, value = rng.choice(paths)
        spec = next((s for p, s, _ in step_head.slots(next(t for t in tools if t["name"] == did.tool)["parameters"]) if p == path), {})
        pool = [v for v in dict.fromkeys(m.value for m in state.marks if not isinstance(m.value, (list, dict)) and not m.piece) if _of_type(v, spec) and not _same(v, value)]
        words = str(value).split()
        said = _said(value, turn.text)
        if isinstance(value, str) and said and rng.random() < 0.35:     # too much or too little of the words
            after = turn.text[said[1]:].split()
            cut = " ".join(words[:-1]) if len(words) > 1 and rng.random() < 0.5 else " ".join([value, *after[:rng.randint(1, 2)]]) if after else ""
            pool = [cut] if cut and cut != value else pool
        if pool:
            wrong = rng.choice(pool)
            args = _put_in(did.args, path, wrong)
            out.append(row(did.tool, args, path))
    return out


def _of_type(value: Any, spec: dict) -> bool:
    kind = spec.get("type", "string")
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return number if kind in ("integer", "number") else isinstance(value, str) and not spec.get("enum") if kind == "string" else False


def _put_in(args: dict, path: tuple, value: Any) -> dict:
    out = dict(args)
    out[path[0]] = value if len(path) == 1 else _put_in(out[path[0]], path[1:], value)
    return out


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
