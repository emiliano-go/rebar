"""The step head on chats and tools it never saw: each choice and value on its own, and whole turns
played through the serving loop, where every step must be right and none too many.

    python -m training.step.exam [--model DIR] [--worlds FILE] [--count N]"""
from __future__ import annotations

import argparse
import itertools
import random
import time
from collections import Counter
from pathlib import Path

from organ.graph import step_head
from organ.graph.turn_graph import TurnGraph
from training.step.rows import Row, Turn, _node, _same, rows


def pieces(head: step_head.StepHead, some: list[Row]) -> dict[str, str]:
    hit, all_ = Counter(), Counter()
    for at in range(0, len(some), 64):
        part = [r for r in some[at:at + 64] if head.fits([(r.first, r.second)])]
        for r, (start, end, _) in zip(part, head.point([r.first for r in part], [r.second for r in part])):
            all_[r.kind] += 1
            if r.end == 0:
                hit[r.kind] += end == 0
            elif r.kind == "value":
                hit[r.kind] += r.second[start:end].strip() == r.second[r.start:r.end].strip() and end > 0
            else:
                hit[r.kind] += r.start <= start < r.end
    return {k: "%d/%d" % (hit[k], n) for k, n in all_.items()}


def _equal(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(_same(a[k], b[k]) if not isinstance(b[k], (list, dict)) else a[k] == b[k] for k in b)


def turn_right(head, tools: list[dict], turns: list[Turn], upto: int, why: Counter) -> bool:
    """The last of `turns` played: its steps come from the head, their results from the record."""
    graph = TurnGraph()
    for at, turn in enumerate(turns[:upto + 1]):
        request = _node(graph, at, "request", {"text": turn.text, "needs": "", "required": True})
        if at < upto:
            for did in turn.steps:
                call = _node(graph, at, "call", {"tool": did.tool, "args": did.args}, request)
                _node(graph, at, "miss" if did.failed else "evidence", {"value": did.back if did.back is not None else {"ok": True}, "status": "failed" if did.failed else "done"}, request, (call,))
    # a step that only fails need not be taken: knowing better is right too
    left = [d for d in turn.steps]
    for _ in range(12):
        got = step_head.plan(graph, tools, head)
        for step in got.steps:
            did = next((d for d in left if d.tool == step.tool and _equal(step.args, d.args)), None)
            if did is None:
                wanted = [d for d in left if d.tool == step.tool]
                why["other value" if wanted else "wrong step" if left else "a step too many"] += 1
                return False
            left.remove(did)
            call = _node(graph, upto, "call", {"tool": did.tool, "args": did.args}, request)
            _node(graph, upto, "miss" if did.failed else "evidence", {"value": did.back if did.back is not None else {"ok": True}, "status": "failed" if did.failed else "done"}, request, (call,))
        if got.end != "wait":
            open_ = [d for d in left if not d.failed]
            if open_:
                why["asked too early" if got.end == "ask" else "stopped too early"] += 1
            elif got.end != turn.end:
                why["ended with %s, not %s" % (got.end, turn.end)] += 1
            return not open_ and got.end == turn.end
    why["never ended"] += 1
    return False


def played(head, chats: list[tuple[str, list[dict], list[Turn]]]) -> None:
    hit, all_, why = Counter(), Counter(), {}
    began, turns_ = time.time(), 0
    for shape, tools, turns in chats:
        for at in range(len(turns)):
            turns_ += 1
            all_[shape] += 1
            hit[shape] += turn_right(head, tools, turns, at, why.setdefault(shape, Counter()))
    print("== turns %d/%d, %.2fs a turn" % (sum(hit.values()), sum(all_.values()), (time.time() - began) / max(1, turns_)), flush=True)
    for shape, n in sorted(all_.items()):
        print("==   %-10s %d/%d  %s" % (shape, hit[shape], n, dict(why[shape].most_common(4))), flush=True)


def held_out(worlds: Path | None, count: int) -> dict[str, list]:
    from training.step import open_data, worlds as made
    rng = random.Random(9)
    out = {"single": [("single", t, x) for t, x in itertools.islice(open_data.single("xlam_test.jsonl"), count)],
           "real": [("real", t, x) for t, x in open_data.chats(True) if any(d.back is not None for turn in x for d in turn.steps)][:count]}
    if worlds:
        some = [(r["shape"], r["tools"], r["turns"]) for r in made.read(worlds) if r["held"]]
        rng.shuffle(some)
        out["worlds"] = some[:count * 2]
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--model", type=Path)
    args.add_argument("--worlds", type=Path)
    args.add_argument("--count", type=int, default=150)
    a = args.parse_args()
    if a.model:
        from model import rust_encoder
        rust_encoder.ONNX_ROOT = a.model / "onnx"
    head = step_head.StepHead(a.model / "models" / "step" if a.model else step_head.FOLDER)
    for name, chats in held_out(a.worlds, a.count).items():
        rng = random.Random(3)
        print("== %s" % name, pieces(head, [r for _, t, x in chats for r in rows(t, x, rng)]), flush=True)
        played(head, chats)


if __name__ == "__main__":
    main()
