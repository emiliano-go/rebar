"""Build a reasoning corpus where every derivation step is written out.

The thinking arms so far use a carry chain over a flat digit list. That is a
linear scan: n steps, each one feeding the next, and the only thing that
changes is the carry. The measured wall (report 62) is composition past ~54 B,
so the next corpus has to be *tree shaped*: each step reduces one innermost
group and the value it produces is read many steps later, at a different place
in the text.

A document is one reduction:

    E ((3+4)*2)
    S (3+4)=7
    S (7*2)=14
    ANS 14

`--chain 0` writes the same problems without the S lines, which is the control
arm: same distribution of answers, no visible work.

Two independent implementations must agree before a document is written:

  1. the tree walk produces the step list and the value,
  2. the printed text is reduced by string substitution alone, and every
     step it finds must equal the tree's step,
  3. the final value is re-checked with Python's own `eval` on the E line in an
     empty namespace, so an arithmetic bug in the generator cannot pass.

Subtraction is value-ordered at render time (the larger side is printed first),
so every number in the text is non-negative and a printed group is always
`(digits op digits)`.

Usage:
  mkexpr.py --out /data/ornith-byte/text/expr-cot --mb 60 --chain 1
  mkexpr.py --out /data/ornith-byte/text/expr-direct --mb 60 --chain 0 \
            --val-direct /data/ornith-byte/text/expr-cot-val-direct.txt

Then mkplain.py turns each -train.txt / -val.txt pair into shards.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

SEP = b"\n<|doc|>\n"
OPS = "+-*"
GROUP = re.compile(r"^(\d+)([+\-*])(\d+)$")
EMPTY = {"__builtins__": {}}


def value(t):
    """Value of a tree node. Subtraction nodes never go below zero."""
    if isinstance(t, int):
        return t
    op, a, b = t
    av, bv = value(a), value(b)
    if op == "+":
        return av + bv
    if op == "-":
        return av - bv if av >= bv else bv - av
    return av * bv


def render(t):
    """Source text with every operation parenthesized and values non-negative."""
    if isinstance(t, int):
        return str(t)
    op, a, b = t
    if op == "-" and value(a) < value(b):
        a, b = b, a
    return "(" + render(a) + op + render(b) + ")"


def gen_tree(depth, leaf, rng):
    if depth <= 0:
        return rng.randint(1, leaf)
    return (rng.choice(OPS), gen_tree(depth - 1, leaf, rng), gen_tree(depth - 1, leaf, rng))


def tree_steps(t, out=None):
    """Reduction over the tree in its own order, for the cross-check."""
    """Leftmost-innermost reduction, produced from the tree."""
    steps = [] if out is None else out
    if isinstance(t, int):
        return steps, t
    op, a, b = t
    steps, av = tree_steps(a, steps)
    steps, bv = tree_steps(b, steps)
    if op == "-" and av < bv:
        op, av, bv = "-", bv, av
    val = av + bv if op == "+" else (av - bv if op == "-" else av * bv)
    steps.append((av, op, bv, val))
    return steps, val


def string_steps(src):
    """Reduce the printed text by substitution only. Independent of the tree."""
    cur = src
    steps = []
    while True:
        best = None
        for m in re.finditer(r"\(([^()]*)\)", cur):
            if GROUP.match(m.group(1)):
                best = m
                break
        if best is None:
            break
        a, op, b = GROUP.match(best.group(1)).groups()
        av, bv = int(a), int(b)
        val = av + bv if op == "+" else (av - bv if op == "-" else av * bv)
        assert val >= 0, (cur, best.group(0), val)
        steps.append((av, op, bv, val))
        cur = cur[: best.start()] + str(val) + cur[best.end():]
    return steps, int(cur)


def degenerate(step):
    """A step a copy could get right without doing the arithmetic.

    `0` as an operand makes `a+0=a` and `a*0=0`; `1` with `*` makes `a*1=a`.
    Such steps let a model score without reducing anything, so the document is
    dropped instead.
    """
    a, op, b, _v = step
    if a == 0 or b == 0:
        return True
    return op == "*" and (a == 1 or b == 1)


def n_ops(t):
    if isinstance(t, int):
        return 0
    return 1 + n_ops(t[1]) + n_ops(t[2])


def doc_from(problem, chain):
    """The chain is what the printed text implies, not the tree's own order.

    A `-` node prints its larger side first, which moves that subtree's groups
    ahead of the other side's. Deriving the S lines from the tree would then
    print steps in an order the reader cannot follow in the text.
    """
    src = render(problem)
    steps, val = string_steps(src)
    assert val == value(problem), (src, val, value(problem))
    assert len(steps) == n_ops(problem), (src, len(steps), n_ops(problem))
    body = "E " + src + "\n"
    if chain:
        for av, op, bv, v in steps:
            body += "S %d%s%d=%d\n" % (av, op, bv, v)
    body += "ANS %d" % val
    return body, src, steps, val


def check(doc, src, steps, val, problem, chain):
    """Every claim in the text is re-derived, or nothing is written."""
    # 1. the printed S lines must be exactly the chain the text reduces to
    lines = doc.split("\n")
    printed = []
    for ln in lines[1:-1]:
        head, rest = ln.split(" ", 1)
        assert head == "S", ln
        a, op, b, v = re.match(r"^(\d+)([+\-*])(\d+)=(\d+)$", rest).groups()
        printed.append((int(a), op, int(b), int(v)))
    assert printed == (steps if chain else []), (doc, printed, steps, chain)
    # 2. the same arithmetic, found by walking the tree instead of the text
    tree, tval = tree_steps(problem)
    assert sorted(tree) == sorted(steps), (src, sorted(tree), sorted(steps))
    assert tval == val
    # 3. the answer must match Python on the source text
    assert eval(src, EMPTY) == val, (src, val)
    assert doc.rsplit("\n", 1)[-1] == "ANS %d" % val, doc


def build(mb, chain, min_depth, max_depth, leaf, max_val, holdout_every, seed):
    """Problems as (chain text, direct text).

    Both texts for the same problem are produced together, so the control arm
    sees exactly the problems the chain arm saw. The byte budget counts the
    text of the mode being written.
    """
    rng = random.Random(seed)
    train, val = [], []
    used = 0
    docs = 0
    attempts = 0
    dropped = 0
    t0 = time.time()
    while used < mb * 1e6:
        attempts += 1
        depth = rng.randint(min_depth, max_depth)
        problem = gen_tree(depth, leaf, rng)
        if value(problem) > max_val:
            dropped += 1
            continue
        doc, src, steps, ans = doc_from(problem, True)
        if any(s[3] > max_val or s[2] > max_val for s in steps):
            dropped += 1
            continue
        if any(degenerate(s) for s in steps):
            dropped += 1
            continue
        check(doc, src, steps, ans, problem, True)
        direct = "E " + src + "\nANS %d" % ans
        check(direct, src, steps, ans, problem, False)
        docs += 1
        used += len(doc) if chain else len(direct)
        (val if docs % holdout_every == 0 else train).append((doc, direct))
    return train, val, {"problems": docs, "attempts": attempts, "dropped": dropped,
                        "mb": round(used / 1e6, 3),
                        "elapsed_s": round(time.time() - t0, 1)}


def blocks(pairs, chain, per_doc):
    """Group reductions into documents.

    iter_docs drops any piece under 256 bytes, and one reduction is about 100,
    so a document has to hold several or the shard comes out empty.
    """
    out, cur, size = [], [], 0
    for p in pairs:
        text = p[0] if chain else p[1]
        cur.append(text)
        size += len(text) + 2
        if len(cur) >= per_doc and size >= 384:
            out.append(("\n\n".join(cur)).encode() + SEP)
            cur, size = [], 0
    if cur:
        body = "\n\n".join(cur).encode()
        if len(body) < 256 and out:
            out[-1] = out[-1][: -len(SEP)] + b"\n\n" + body + SEP
        else:
            assert len(body) >= 256, (len(body), body[:80])
            out.append(body + SEP)
    return out


def write(path, payloads):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        for d in payloads:
            f.write(d)
    print("wrote %-42s %8.2f MB %6d docs" % (p.name, p.stat().st_size / 1e6, len(payloads)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="prefix; writes <out>-train.txt / <out>-val.txt")
    ap.add_argument("--mb", type=float, default=60.0)
    ap.add_argument("--chain", type=int, default=1, help="1 writes the S lines, 0 omits them")
    ap.add_argument("--min-depth", type=int, default=1)
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--leaf", type=int, default=9, help="leaves are drawn from 1..leaf")
    ap.add_argument("--max-val", type=int, default=9999)
    ap.add_argument("--holdout-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-doc", type=int, default=8,
                    help="reductions per document; iter_docs drops pieces under 256 B")
    ap.add_argument("--val-direct", default="",
                    help="also write the val document in control form: same problems, no S lines")
    a = ap.parse_args()

    train, val, stats = build(a.mb, a.chain, a.min_depth, a.max_depth, a.leaf,
                              a.max_val, a.holdout_every, a.seed)
    tb = blocks(train, a.chain, a.per_doc)
    vb = blocks(val, a.chain, a.per_doc)
    write(str(a.out) + "-train.txt", tb)
    write(str(a.out) + "-val.txt", vb)
    if a.val_direct:
        # the answer must be reached with no work shown
        write(a.val_direct, blocks(val, 0, a.per_doc))
    stats["train_docs"] = len(tb)
    stats["val_docs"] = len(vb)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
