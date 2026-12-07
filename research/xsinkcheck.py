"""Is the no-tail trace task solvable without counting k? (CPU, no model)

Claim under test: xtrace's edge lists are built from two disjoint node sets, the
chain and the distractor pool, so no distractor edge can leave a chain node.
Without --tail that makes the answer the unique sink of the walk that starts at
GO, and "follow the edge whose source is the current node until it stops" solves
every k. With --tail one edge leaves the answer node, so the walk continues past
it and only counting k hops gives the right node.

Reports, per arm shape, the fraction of examples where the walk-to-sink answer
equals the correct answer.
"""

import sys

import numpy as np

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from xtrace import gen_one, node_name  # noqa: E402

N = 400


def walk(text, nedges):
    """Parse the generated text and return the sink reached from GO."""
    lines = text.split(b"\n")
    start = None
    edges = {}
    for ln in lines:
        if ln.startswith(b"GO "):
            start = ln[3:]
        elif b">" in ln and len(ln) == 5:
            edges[ln[:2]] = ln[3:]
    if start is None:
        return None
    seen, cur = {start}, start
    while cur in edges and edges[cur] not in seen:
        cur = edges[cur]
        seen.add(cur)
    return cur


def measure(kmax, nedges, tail):
    rng = np.random.default_rng(7)
    hits = 0
    for _ in range(N):
        k = int(rng.integers(1, kmax + 1))
        txt, apos, _sp, _st, meta = gen_one(k, nedges, rng, tail=tail)
        sink = walk(txt, nedges)
        hits += int(sink == meta["ans"])
    return hits / N


def main():
    print(f"{'arm':>22} {'kmax':>4} {'nedges':>6} {'tail':>5} {'walk-to-sink':>13}")
    for name, kmax, nedges, tail in [("e6 shape", 5, 6, False), ("e9 shape", 6, 9, False),
                                     ("t4 shape", 3, 4, True), ("t5 shape", 4, 5, True),
                                     ("d10 shape", 10, 12, True)]:
        print(f"{name:>22} {kmax:>4} {nedges:>6} {str(tail):>5} {measure(kmax, nedges, tail):>13.3f}")

    # and the same shapes with the tail removed, to show the tail is what closes it
    print()
    print(f"{'e9 without --tail':>22} {6:>4} {9:>6} {str(False):>5} {measure(6, 9, False):>13.3f}")
    print(f"{'t4 without --tail':>22} {3:>4} {4:>6} {str(False):>5} {measure(3, 4, False):>13.3f}")


if __name__ == "__main__":
    main()
