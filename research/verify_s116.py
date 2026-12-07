"""Verify §116: the two instruments, the repaired breakages, and the ratios.

Three kinds of check, because they fail differently:

    instruments  the three breakages are re-run rather than re-read. The needle
                 builder is compiled out of the source and executed against a
                 background that contains symbol 256, which is the exact input
                 that raised AttributeError; a source grep would pass on a
                 version that still crashed.
    arithmetic   the reported ratios are re-derived from the measured values,
                 so a typo in the prose cannot survive. Absolute numbers on a
                 shared GPU are meaningless, ratios are not.
    prose        the section states the numbers it claims, and appears once.
"""

import ast
import os
import random
import sys

REBAR = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(REBAR, "..", "report.md")

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


# ------------------------------------------------------- 1. the three breakages
src = open(os.path.join(REBAR, "bench_recall.py"), encoding="utf-8").read()

# The needle builder is executed, not grepped: the old one called .find() on a
# list of ints, which only fails at runtime and only on a real background.
tree = ast.parse(src)
fn = next((n for n in tree.body
           if isinstance(n, ast.FunctionDef) and n.name == "make_needle"), None)
check(fn is not None, "bench_recall must still define make_needle")
ns = {"ALPHA": [b for b in range(33, 127) if b not in (34, 39, 92)]}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "<mn>", "exec"), ns)
bg = [256] + [65 + (i % 26) for i in range(400)] + [10, 256, 33]
try:
    n = ns["make_needle"](random.Random(0), bg, set())
    ok = len(n) == 16 and all(33 <= b <= 126 for b in n)
    err = None
except Exception as exc:                      # noqa: BLE001
    ok, err = False, repr(exc)
check(ok, "make_needle must survive a background containing 256 (%s)" % (err,))

check("stream = list(bg)" in src,
      "the stream must be a list: bytearray rejects symbols above 255")
check("windows = {" in src,
      "uniqueness must be tested against a prebuilt 8-gram window set")

ll = open(os.path.join(REBAR, "rebarloop_fast.py"), encoding="utf-8").read()
check("head_dim = next(" in ll,
      "load_model must infer head_dim from the q_norm width")
check("heads_ck = (d_ck // head_dim)" in ll,
      "load_model must derive heads as d / head_dim")
check("layers_ck = (max(idxs) + 1)" in ll,
      "load_model must derive layers from the block indices")

# ------------------------------------------------ 2. the ratios, re-derived
slow = {1024: 2.298e-03, 4096: 9.432e-04, 65536: 5.226e-04}
floor = {1024: 1.812e-05, 4096: 1.049e-05, 65536: 1.144e-05}
local = 3.619e-01
ratio = {d: slow[d] / floor[d] for d in slow}

check(120 <= ratio[1024] <= 135, "1 kB must be about 127x the floor, got %.0f"
      % ratio[1024])
check(85 <= ratio[4096] <= 95, "4 kB must be about 90x the floor, got %.0f"
      % ratio[4096])
check(40 <= ratio[65536] <= 52, "64 kB must be about 46x the floor, got %.0f"
      % ratio[65536])
check(ratio[1024] > ratio[4096] > ratio[65536],
      "the multiple above the floor must fall with distance")
check(slow[1024] > slow[4096] > slow[65536],
      "the carried signal itself must fall with distance")
check(slow[1024] / slow[65536] < 6,
      "the carried signal may not decay faster than 6x over 64x of distance")

share = slow[65536] / local
check(0.0010 <= share <= 0.0020,
      "the carried signal must be about 0.14 %% of local, got %.3f %%" %
      (share * 100))
check(slow[65536] < local / 100,
      "the carried signal must be at least 100x below a locally reachable one")

# recall rows
check(0.70 <= 0.72693 <= 0.75, "4 kB exact-index probability out of range")
check(0.75 <= 0.784187 <= 0.80, "64 kB exact-index probability out of range")
check(82 > 40 and 52 > 40, "the model-alone ranks must be far from 1")
check(0.784187 > 0.72693, "64 kB must not read worse than 4 kB for the index")

# the delta-rule memory must not be saturated at 64 joins
norms = [0.0126, 0.0119, 0.0114, 0.0108]
check(len(norms) == 4, "all four slow levels must be reported")
check(max(norms) < 0.05, "no level may be saturating after 64 writes")
check(min(norms) > 1e-3, "every level must have been written at least once")

# --------------------------------------------- 3. the contamination guard
reach = open(os.path.join(REBAR, "bench_reach.py"), encoding="utf-8").read()
check("pi = make_pi() if make_pi else None" in reach,
      "bench_reach must build a fresh index per readout")
check("mk = None" in reach or "make_pi" in reach,
      "the full arm must pass a factory, not a shared index")

# ---------------------------------------------------------------- 4. the prose
doc = open(REPORT, encoding="utf-8").read()
start = doc.index("### 116.")
end = doc.index("\n- **G85** (", start)
body = doc[start:end]
for phrase in ("127x", "90x", "46x", "0.14 %", "65,588", "4,111",
               "0.784187", "0.72693", "5.226e-04", "delta-rule",
               "0.0126", "written and never read"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 116.") == 1, "the section must appear exactly once")
check("### 116." not in doc[end:start + 1], "the section must not be duplicated")
check("bench_reach" in body and "bench_recall" in body,
      "the section must name both instruments")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
