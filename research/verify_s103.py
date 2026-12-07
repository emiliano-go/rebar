"""Verify §103: the slow clock's level periods are tiles, and `4^l × tile` sets
both the length a level needs and the span it holds.

The claim has two halves that fail differently.  The arithmetic is a property of
`SlowPath.level_for`, so the probe's duplicated rule is checked against the
module tile by tile rather than against the same arithmetic written twice.  The
observation is a property of the model, so the logged norms are checked for the
exact partition: written levels are above 0.008, unwritten ones are exactly 0.0,
and the two sets are the four levels between them.
"""
import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

from v2 import SlowPath  # noqa: E402
from xclock import predicted_counts, BRANCH  # noqa: E402

REBAR = "/home/eclipse/Documents/GitHub/rebar"
REP = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
RUNS = "/data/ornith-byte/runs"

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def cells():
    with open(f"{RUNS}/xclock.out") as f:
        return [json.loads(l) for l in f if l.strip()]


# -- 1. the probe's rule is the module's rule ---------------------------------
sp = SlowPath(d=8, levels=4, branch=BRANCH)
check(BRANCH == 4, "SlowPath.branch is no longer 4, so the 4**lvl periods moved")
for n_tiles in (1, 2, 4, 8, 16, 64, 80):
    want = [0, 0, 0, 0]
    for i in range(n_tiles):
        want[sp.level_for(i)] += 1
    check(predicted_counts(n_tiles, 4) == want,
          f"probe's rule disagrees with level_for at n_tiles={n_tiles}")


# level l writes on every 4**l-th tile and nowhere else, so at exactly 4**l tiles
# level l has been written once
for lvl in (1, 2, 3):
    got = predicted_counts(BRANCH ** lvl, 4)
    check(got[lvl] == 1, f"level {lvl} is not written exactly once at {BRANCH**lvl} tiles")
    check(predicted_counts(BRANCH ** lvl - 1, 4)[lvl] == 0,
          f"level {lvl} writes before {BRANCH**lvl} tiles have accumulated")


# -- 2. the five logged cells match the table --------------------------------
got = {(c["tile"], c["seq"]): c for c in cells()}
WANT = {
    (1024, 2048): (2, [2, 0, 0, 0], [0]),
    (1024, 4096): (4, [3, 1, 0, 0], [0, 1]),
    (512, 2048): (4, [3, 1, 0, 0], [0, 1]),
    (256, 2048): (8, [6, 2, 0, 0], [0, 1]),
    (256, 4096): (16, [12, 3, 1, 0], [0, 1, 2]),
}
check(set(got) == set(WANT), f"logged cells are {sorted(got)}, not the five in the table")
for key, (n_tiles, writes, live) in WANT.items():
    c = got.get(key)
    if c is None:
        continue
    check(c["n_tiles"] == n_tiles, f"{key} has {c['n_tiles']} tiles, not {n_tiles}")
    check(c["writes_per_level"] == writes, f"{key} writes per level are {c['writes_per_level']}")
    check(c["planned"] == live, f"{key} planned levels are {c['planned']}")
    check(c["agrees"] is True, f"{key} is logged as a disagreement")
    check(c["reach_bytes"] == [BRANCH ** l * key[0] for l in range(4)],
          f"{key} reach is {c['reach_bytes']}")


# -- 3. the observation backs the prediction ---------------------------------
for key, c in got.items():
    wrote = [i for i, v in enumerate(c["norms"]) if v > 0.0]
    check(wrote == c["planned"], f"{key} wrote {wrote}, planned {c['planned']}")
    check(wrote == c["wrote"], f"{key} recorded wrote={c['wrote']} but norms say {wrote}")
    for i, v in enumerate(c["norms"]):
        if i in wrote:
            check(v > 0.008, f"{key} level {i} wrote but its norm is only {v}")
        else:
            check(v == 0.0, f"{key} level {i} was not written but reads {v}")


# -- 4. tile, not sequence, is the variable -----------------------------------
check(len(got[(1024, 2048)]["wrote"]) == 1,
      "the tile 1024 / seq 2048 cell is no longer the single-level case §91 recorded")
check(len(got[(256, 2048)]["wrote"]) == 2,
      "tile 256 at the same 2,048 bytes does not reach a second level")
check(len(got[(256, 4096)]["wrote"]) == 3, "tile 256 at 4,096 bytes does not reach a third level")
check(len(got[(1024, 4096)]["wrote"]) == 2, "tile 1024 at 4,096 bytes does not reach two levels")
# the same length, two tiles apart, must differ
check(len(got[(256, 2048)]["wrote"]) > len(got[(1024, 2048)]["wrote"]),
      "shrinking the tile at fixed length did not add a level, so the tile law is wrong")
# and the span ladder moves down with the tile
check(got[(256, 2048)]["reach_bytes"][1] < got[(1024, 2048)]["reach_bytes"][1],
      "a smaller tile did not shorten level 1's span")


# -- 5. the probe measures activation, not quality ---------------------------
src = open(f"{REBAR}/xclock.py").read()
check("/data/ornith-byte/corpus/train.bin" in src, "probe does not read real corpus bytes")
check(".backward()" not in src, "probe trains, so it is not an activation measurement")
check("no_grad" in src, "probe's forward is not in no_grad")
for cell in ("--grid", "--out"):
    check(cell in src, f"probe lost {cell}")


# -- 6. the report says what the logs say -----------------------------------
doc = open(REP).read()
check("### 103." in doc, "no §103 section")
for s in ("4^l", "`tile 256`", "12 / 3 / 1 / 0", "6 / 2 / 0 / 0", "0.0084", "16 tiles",
          "1,024 / 4,096 / 16,384 / 65,536"):
    check(s in doc, f"report does not carry {s!r}")
check("G70" in doc and "4^l × tile" in doc,
      "the report does not respecify G70 in terms of 4^l × tile")

print(f"{'FAIL' if fails else 'OK'} {n} checks")
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
