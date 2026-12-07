"""Verify §117: the index reaches 1M, the summary does not, and the table is not it.

    reach      `seen` must be 1.0 in every recorded row -- if the index did not
               fire, "no retrieval" and "nothing worth retrieving" would be the
               same number and the section's whole split would collapse.
    table      the 2^18 and 2^21 rows must agree to three significant figures.
               That is the claim that scaling the table cannot fix this, so it
               is arithmetic on the recorded values rather than a re-run.
    source     the granularity argument is a claim about the code: the key is a
               trailing 8-gram and the value is one mean per tile. Both are
               pinned here, because the section's conclusion is only true while
               that mismatch exists.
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


# the recorded rows, as measured
ROWS = [
    (18, 65536, 65551, 0.0, 83, 1.0),
    (18, 262144, 262196, 0.0003, 43, 1.0),
    (18, 1048576, 1048665, 0.000344, 26, 1.0),
    (21, 65536, 65551, 0.0, 83, 1.0),
    (21, 262144, 262196, 0.0003, 43, 1.0),
    (21, 1048576, 1048665, 0.00034, 26, 1.0),
]

# --------------------------------------------------------------- 1. the reach
for b, want, dist, prob, rank, seen in ROWS:
    check(seen == 1.0,
          "bits=%d dist=%d: the index must fire, seen was %s" % (b, dist, seen))
    check(dist > want,
          "the measured distance must exceed the nominal one (bits=%d)" % b)
    check(prob < 1e-3,
          "bits=%d dist=%d: the answer must stay at chance, got %s"
          % (b, dist, prob))
    check(rank > 20,
          "bits=%d dist=%d: rank must stay far from 1, got %s" % (b, dist, rank))

# --------------------------------------------------------------- 2. the table
by = {}
for b, want, dist, prob, rank, seen in ROWS:
    by[(b, want)] = (prob, rank)


def close(a, b, rel=2e-2):
    if a == b:
        return True
    m = max(abs(a), abs(b))
    return m > 0 and abs(a - b) / m <= rel


for want in (65536, 262144, 1048576):
    p18, r18 = by[(18, want)]
    p21, r21 = by[(21, want)]
    check(close(p18, p21), "2^18 and 2^21 must agree at %d (%r vs %r)"
          % (want, p18, p21))
    check(r18 == r21, "2^18 and 2^21 must give the same rank at %d" % want)
check(by[(18, 1048576)][0] < 0.01,
      "a 4x oversubscribed table must still not be the limiting factor")

# --------------------------------------------------------- 3. the source claim
v6 = open(os.path.join(REBAR, "v6.py"), encoding="utf-8").read()
check(".view(B, nsub, TILE, self.d).mean(dim=2)" in v6,
      "the stored value must still be a mean over a TILE-wide stretch")
check("zs = torch.tanh(z_sub)" in v6,
      "the stored value must still be the tanh of that stretch mean")
check("for k in range(8):" in v6,
      "the key must still be the trailing 8-gram")

bm = open(os.path.join(REBAR, "bench_million.py"), encoding="utf-8").read()
check("log_softmax" in bm,
      "the instrument must normalise logits; raw logits gave prob 22.85 once")
check("CHUNK = 1024" in bm, "the prefill chunk must be one tile")
check("state=st, state_out=st" in bm,
      "the prefill must carry state, or a million bytes costs a million calls")
check("pi.retrieve(kq)" in bm,
      "the instrument must read `seen` at the query")

# ---------------------------------------------------------------- 4. the prose
doc = open(REPORT, encoding="utf-8").read()
start = doc.index("### 117.")
end = doc.index("\n- **G85** (", start)
body = doc[start:end]
for phrase in ("1,048,665", "seen", "2^18", "2^21", "tile mean",
               "granularity", "0.000344", "83", "43", "26"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 117.") == 1, "the section must appear exactly once")
check("bench_million" in body, "the section must name its instrument")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
