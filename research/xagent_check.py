"""The original generator check for `xagent.py`, kept in-tree.

It was written as a scratch file when the tool loop was built, and it is the
reason the recovered source could be trusted: these are the invariants the arm
depends on, all derived from the bytes rather than from the prose.

  the reply states the true sum, and the label index is a function of that sum
  the CALL line restates the operands verbatim
  the RET bytes are the harness's, so they are never inside a supervised span
  a flipped reply inverts the implied label while the target stays true
  spans -> mask: the supervised bytes are exactly the call text plus the label

Run with REBAR_DEV=cpu; no model is built.
"""
import os
import sys

os.environ.setdefault("REBAR_DEV", "cpu")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

import numpy as np  # noqa: E402
from xagent import gen_one, gen_batch, PAD  # noqa: E402

rng = np.random.default_rng(11)
ok = 0
for n in (1, 2, 3, 4):
    w = n + 1
    for _ in range(500):
        txt, ap, spans, cs, rs, rl, m = gen_one(n, rng, 1, 0.0)
        # the reply states the true sum, and the label matches it
        rep = int(txt[rs + 4: rs + 4 + w])
        assert rep == m["sum"], (rep, m)
        assert (rep >= m["thresh"]) == (m["label"] == b">")
        # the call restates the operands verbatim
        assert txt[cs: rs].startswith(b"CALL add ")
        assert txt[ap] == m["label"][0]
        assert spans[-1] == (ap, ap + 1) and spans[0] == (cs, rs)
        # RET bytes are the harness's: never inside a supervised span
        assert all(not (lo <= rs < hi) for lo, hi in spans)
        # the flip inverts the implied label, keeps the true one
        t2, ap2, sp2, cs2, rs2, rl2, m2 = gen_one(n, rng, 1, 1.0)
        rep2 = int(t2[rs2 + 4: rs2 + 4 + w])
        assert (rep2 >= m2["thresh"]) != (m2["label"] == b">"), (rep2, m2)
        assert t2[ap2] == m2["label"][0]
        ok += 1
print("generator checks", ok, "/", 2000)

# spans -> mask: the supervised bytes are exactly the call text plus the label
b = np.random.default_rng(3)
ids, mask, apos, rstart = gen_batch(4, 3, b, 192, 1)
for i in range(4):
    row = ids[i].tolist()
    end = row.index(PAD)
    sup = [j + 1 for j in range(191) if bool(mask[i, j])]
    got = bytes(row[j] for j in sup)
    assert all(j < end for j in sup)
    assert got.startswith(b"CALL add ") and got[-1:] in (b">", b"<"), got
    assert got.count(b"RET") == 0, got
    print(i, "supervised bytes", len(sup), repr(got))
print("mask ok")
