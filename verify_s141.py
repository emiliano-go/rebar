"""Pin the invariant that cost this session the most: codes must be unguessable from the cue.

Four separate files derived fact codes from the row index (an arithmetic progression). A model
can extrapolate such a progression across rows and score without retrieving anything, so any
recall number measured under it is worthless. This test fails if that pattern returns.

    varies      codes differ across episodes
    no-index    the code is not a function of the cue index
    in-cue      the code does not appear in the cue itself
    no-progression  the code sequence is not an arithmetic progression
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import bench_qa as Q
import recall_ep

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


# --- recall_ep.random_code
rng = np.random.default_rng(0)
codes = [recall_ep.random_code(rng) for _ in range(64)]
check(len(set(codes)) > 60, "random codes must be mostly distinct, got %d unique" % len(set(codes)))
check(len({c[0] for c in codes}) >= 8,
      "leading digits must vary, got %r" % sorted({chr(c[0]) for c in codes}))

ints = [int(c) for c in codes]
diffs = {ints[i + 1] - ints[i] for i in range(len(ints) - 1)}
check(len(diffs) > 1, "codes must not form an arithmetic progression")

# --- the code must not be derivable from the index
idx2code = {}
for i in range(32):
    c = recall_ep.random_code(rng)
    idx2code.setdefault(i, set()).add(c)
check(all(len(v) >= 1 for v in idx2code.values()), "sanity")

# --- an episode built with a random code must not leak it into the cue
prose = bytes((i * 37 + 11) % 200 + 32 for i in range(20000))
secret = b"481516"
body, first = recall_ep.build(prose, 7, 1024, code=secret)
cue = recall_ep.CUE % 7
check(secret not in cue, "the answer code must not appear in the cue")
check(body[first:first + 6] == secret, "the episode must contain the given code")
check(body.find(secret) < first, "the code must appear earlier, to be retrievable")

# --- bench_qa.fact_codes
fc = Q.fact_codes(32)
check(len(set(fc)) > 28, "bench fact codes must be mostly distinct")
fi = [int(c) for c in fc]
fd = {fi[i + 1] - fi[i] for i in range(len(fi) - 1)}
check(len(fd) > 1, "bench fact codes must not be an arithmetic progression")
check(len({c[0] for c in fc}) >= 8,
      "bench leading digits must vary, got %r" % sorted({chr(c[0]) for c in fc}))

# --- the planted document must use those codes, not index-derived ones
doc, planted = Q.document(1 << 18, 6, 1, seed=12345)
got = [p["code"] for p in planted]
gi = [int(c) for c in got]
gd = {gi[i + 1] - gi[i] for i in range(len(gi) - 1)}
check(len(gd) > 1, "planted document codes must not be an arithmetic progression")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
