"""Verify §118: the store is correct at 1M, the readout is not, and the probe reads
what the query sees.

    store      the two value modes must differ in the direction the section
               claims: next-byte 8 of 8, tile mean 0 of 8, same seen. This is
               arithmetic on the recorded arms, so a typo cannot survive.
    source     the next-byte value is a code fact and is pinned: the branch must
               store `emb(ids[..., p+1])`, skip the last position of the
               sequence, and leave the tile-mean path untouched by default.
    probe      the read-only guard must be present. Without it the probe reads
               the index after the query window has written itself into it and
               reports a store failure that is not there -- the bug that made
               this section necessary.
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


# --------------------------------------------------------------- the arms
ARMS = {
    ("tile", 65551): (8, 0, 0, 83),
    ("tile", 1048628): (8, 0, 0, 51),
    ("next", 65551): (8, 8, 0, 78),
    ("next", 1048628): (8, 8, 0, 48),
}
N = 8
for (mode, dist), (seen, store, model, rank) in ARMS.items():
    check(seen == N, "%s@%d: every needle must find its key (seen %d)" %
          (mode, dist, seen))
    check(model == 0,
          "%s@%d: the model must not emit the answer yet (%d)" %
          (mode, dist, model))
    if mode == "next":
        check(store == N,
              "next-byte values must retrieve every needle at %d, got %d"
              % (dist, store))
    else:
        check(store == 0,
              "tile means must retrieve none at %d, got %d" % (dist, store))
    check(20 < rank < 120, "%s@%d: rank must stay far from 1, got %d"
          % (mode, dist, rank))
check(ARMS[("next", 1048628)][1] > ARMS[("tile", 1048628)][1],
      "the next-byte value must beat the tile mean at 1M")
check(ARMS[("next", 1048628)][1] == ARMS[("next", 65551)][1],
      "the store must not decay between 64 kB and 1M")

# ------------------------------------------------------------- the source
v6 = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
check('mode = getattr(self, "index_val", "tile")' in v6
      and 'if mode in ("next", "logit", "byte"):' in v6,
      "the position-local branches must be selected by index_val")
check("nxt = ids[:, t0 + sel + 1]" in v6
      and "vals = self.emb(nxt).detach()" in v6,
      "the stored value must be the NEXT byte's embedding")
check("sel = sel[(t0 + sel + 1) < T]" in v6,
      "the last position of a sequence has no next byte and must be skipped")
check("if mode == \"tile\":" in v6,
      "the tile-mean store must run only in tile mode")
check("def _tmean(t, v):" in v6,
      "the masked tile mean must still exist for the padding work")

bm = open(os.path.join(REBAR, "bench_million.py"), encoding="utf-8").read()
check("pi.read_only = True" in bm,
      "the query window must be read-only, or the probe reads its own writes")
# The probe was rewritten to capture queries per chunk (§119), so pin the
# ordering that matters rather than the old call text: the read-only flag must
# be set before any query logits are captured, or the queries read their own
# writes.
check(bm.index("pi.read_only = True") < bm.index("got[q]"),
      "read_only must be set before the query logits are captured")
check("store_top1" in bm and "model_top1" in bm,
      "the instrument must report the store and the model separately")

# --------------------------------------------------------------- the prose
doc = open(REPORT, encoding="utf-8").read()
start = doc.index("### 118.")
end = doc.index("\n- **G85** (", start)
body = doc[start:end]
for phrase in ("1,048,628", "8/8", "0/8", "2^18", "2^22", "idx_proj",
               "read_only", "granularity"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 118.") == 1, "the section must appear exactly once")
check("bench_million" in body, "the section must name its instrument")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
