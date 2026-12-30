"""How the number of past turns in the graph changes speed and accuracy of the step head.

    python -m training.step.depth --worlds FILE [--model DIR] [--case here|back] [--count N]

The last turn of a chat stays the same; N unrelated turns of other chats, with their results, stand
before it. here: all it needs is in the message or found on the way. back: it needs what the turn
N back brought or said. `reach`: the share of values needed from the graph that stand in what the
head is given to read; no head can do better than that."""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter
from pathlib import Path

from organ.graph import state_text, step_head
from organ.graph.turn_graph import TurnGraph
from training.step import worlds as made
from training.step.exam import turn_right
from training.step.rows import Turn, _node, _place, _said

DEPTHS = (0, 1, 2, 4, 8, 16, 32, 64)
CASES = {"here": ("find", "find_set", "several", "codes", "open"), "back": ("back_named",)}


def _play(graph: TurnGraph, at: int, turn: Turn, request: str, did) -> None:
    call = _node(graph, at, "call", {"tool": did.tool, "args": did.args}, request)
    _node(graph, at, "miss" if did.failed else "evidence", {"value": did.back, "status": "failed" if did.failed else "done"}, request, (call,))


def reach(tools: list[dict], turns: list[Turn]) -> tuple[int, int, int]:
    """(values that stand where the head reads, values needed from the graph, pages of the graph)"""
    by, graph = {t["name"]: t for t in tools}, TurnGraph()
    held = needed = cut = 0
    for at, turn in enumerate(turns):
        request = _node(graph, at, "request", {"text": turn.text, "needs": "", "required": True})
        for did in turn.steps:
            if at == len(turns) - 1:
                for name, value in did.args.items():
                    if _said(value, turn.text):
                        continue
                    spec = by[did.tool]["parameters"]["properties"][name]
                    pages = state_text.pages(graph, wanted=step_head.wanted(name, did.tool))
                    needed += 1
                    cut += len(pages)
                    held += any(_place(value, s, step_head.sources(s, name, spec), spec, name) is not None for s in pages)
            _play(graph, at, turn, request, did)
    return held, needed, cut


class Counted:
    """The head, with what it read counted."""

    def __init__(self, head: step_head.StepHead) -> None:
        self.head, self.reads, self.tokens = head, 0, 0
        inner = head.net.states

        def states(encoded):
            self.reads += len(encoded)
            self.tokens += sum(len(e.ids) for e in encoded)
            return inner(encoded)
        head.net.states = states


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--worlds", type=Path, required=True)
    args.add_argument("--model", type=Path)
    args.add_argument("--case", choices=CASES, default="back")
    args.add_argument("--count", type=int, default=40)
    args.add_argument("--held", action="store_true", help="only topics kept from training")
    args.add_argument("--depths", type=int, nargs="*", default=DEPTHS)
    a = args.parse_args()
    if a.model:
        from model import rust_encoder
        rust_encoder.ONNX_ROOT = a.model / "onnx"
    head = Counted(step_head.StepHead(a.model / "models" / "step" if a.model else step_head.FOLDER))
    clock, inner = [0.0], step_head.plan

    def timed(*args, **kw):             # the rounds alone, not the building of the test's graph
        began = time.perf_counter()
        try:
            return inner(*args, **kw)
        finally:
            clock[0] += time.perf_counter() - began
    step_head.plan = timed
    chats = made.read(a.worlds)
    rng = random.Random(5)
    some, seen = [], Counter()
    for r in rng.sample(chats, len(chats)):         # one wording of an episode, the shapes evenly
        key = (r["job"], r["shape"], str([d.args for t in r["turns"] for d in t.steps]))
        if r["shape"] in CASES[a.case] and key not in seen and (r["held"] or not a.held):
            seen[key] += 1
            some.append(r)
    some = sorted(some, key=lambda r: r["shape"])[::max(1, len(some) // a.count)][:a.count]
    print("== %s: %d chats %s" % (a.case, len(some), dict(Counter(r["shape"] for r in some))), flush=True)
    for depth in a.depths:
        right = held = needed = cut = 0
        spent, why = [], Counter()
        head.reads = head.tokens = 0
        for i, r in enumerate(some):
            fill = random.Random(i)
            others = [t for o in fill.sample(chats, min(len(chats), depth + 20)) if o["topic"] != r["topic"] for t in o["turns"] if t.steps and all(s.back is not None for s in t.steps)][:depth]
            turns = [*r["turns"][:-1], *others, r["turns"][-1]]
            got = reach(r["tools"], turns)
            held, needed, cut = held + got[0], needed + got[1], cut + got[2]
            clock[0] = 0.0
            right += turn_right(head.head, r["tools"], turns, len(turns) - 1, why)
            spent.append(clock[0])
        spent.sort()
        n = len(some)
        print("== %-4s turns between %2d | right %2d/%d | reach %3d%% of %d | median %4.0f ms p90 %4.0f | reads %4.1f tokens %5.0f a turn | pages %4.1f a value | %s" % (
            a.case, depth, right, n, 100 * held / max(1, needed), needed, 1000 * spent[n // 2], 1000 * spent[int(n * .9)], head.reads / n, head.tokens / n, cut / max(1, needed), dict(why.most_common(3))), flush=True)


if __name__ == "__main__":
    main()
