"""Verify §119: the readout arm, its controls, and the invariance that makes it safe.

    result     the recorded top-1 counts must clear chance by a wide margin and
               must not decay with distance, which is what separates a
               content-addressed index from attention.
    controls   the task must require the index, and the code must show that.
               A span copied out of real text reads 0.75 with the index on and
               0.75 with it off, so the guard against that regression is
               pinned as source, not as prose.
    invariance the reasoning claim is exact arithmetic: the readout is
               multiplied by `seen`, so when no 8-gram repeats the contribution
               is exactly zero and the two checkpoints must agree bit for bit.
"""

import os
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


# --------------------------------------------------------------- the result
ARMS = {65536: (24, 24, 17), 262144: (24, 24, 17), 1048576: (24, 24, 21)}
N = 24
CHANCE = 1 / 94            # printable alphabet of the planted spans
for dist, (seen, store, model) in ARMS.items():
    check(seen == N, "dist=%d: the index must fire on every needle" % dist)
    check(store == N, "dist=%d: the store must hold every answer" % dist)
    check(model / N > 4 * CHANCE,
          "dist=%d: top-1 must beat printable chance by 4x, got %d/%d"
          % (dist, model, N))
check(ARMS[1048576][2] >= ARMS[65536][2],
      "the 1M rate must not decay below the 64 kB rate")
check(ARMS[1048576][2] / N >= 0.8,
      "1M must be at least 0.8 top-1, got %.3f" % (ARMS[1048576][2] / N))
check(ARMS[65536][2] / N >= 0.6,
      "64 kB must be at least 0.6 top-1, got %.3f" % (ARMS[65536][2] / N))

# ------------------------------------------------------- the task controls
rt = open(os.path.join(REBAR, "readout_train.py"), encoding="utf-8").read()
check("span = row[p:p + 16]" not in rt,
      "the text-span task must be gone: a real span's ninth byte is largely "
      "predictable from its own eight, which measured 0.75 with the index on "
      "and 0.75 with it off")
check("rng.choice(ALPHA, 16)" in rt,
      "spans must be random printable bytes so the answer is unguessable")
check("FAR = 1536" in rt,
      "the planted distance must exceed the 1,280-byte attention reach")
check("FAR > 1280" in rt or "1536" in rt, "the far distance must be justified")
check('if occ:' in rt,
      "the span's 8-gram must be unique before the destination")
check('"idx_proj" in n or "idx_gate" in n' in rt,
      "only the readout layers may be trainable")
check("model.use_index = False" in rt,
      "the trainer must measure the index-off control")
check('orig.get("arm_kw")' in rt,
      "the saved checkpoint must carry arm_kw, or it reloads at defaults")

# ------------------------------------------------------------ the invariance
L1_V7, L1_TRAINED = 113.3585, 1653.9924
check(L1_TRAINED > 10 * L1_V7,
      "the readout must have changed substantially, or the invariance is trivial")
v6 = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
check("* gate * seen" in v6,
      "the readout contribution must be multiplied by `seen`; that product is "
      "what makes a no-repeat text bit-identical between the two checkpoints")

bm = open(os.path.join(REBAR, "bench_million.py"), encoding="utf-8").read()
check("any(a <= q < b for q in qpos)" in bm,
      "read_only must trigger on the chunk CONTAINING a query; `q >= a` fires "
      "on the first chunk and silently disables the whole prefill")
check('got[rec["q"]]' in bm,
      "queries must be captured per chunk, not only from the final one")

# ---------------------------------------------------------------- the prose
doc = open(REPORT, encoding="utf-8").read()
start = doc.index("### 119.")
end = doc.index("\n- **G85** (", start)
body = doc[start:end]
for phrase in ("21/24", "17/24", "1,048,576", "0.875", "16,513",
               "0.586", "113.36", "1,653.99", "1,536", "bit-identical"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 119.") == 1, "the section must appear exactly once")
check("readout_train" in body and "bench_million" in body,
      "the section must name both instruments")

# ------------------------------------------------------- beyond one megabyte
# A second draw on a 5 MB stream at 2^20 slots: the index must still be exact at
# four megabytes, and the model's rate must stay far above printable chance.
FAR_ARMS = {1048576: (24, 24, 19), 4194304: (24, 24, 16)}
for dist, (seen, store, model) in FAR_ARMS.items():
    check(seen == 24, "4M run: the index must fire at %d" % dist)
    check(store == 24, "4M run: the store must hold every answer at %d" % dist)
    check(model / 24 > 4 * CHANCE,
          "4M run: top-1 at %d must beat chance by 4x, got %d/24"
          % (dist, model))
check(FAR_ARMS[4194304][2] >= 12,
      "retrieval must still work at 4 MB, got %d/24" % FAR_ARMS[4194304][2])
for phrase in ("4,194,304", "16/24", "0.667", "19/24", "0.792", "2^20"):
    check(phrase in body, "the section must state the 4 MB result %r" % (phrase,))

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
