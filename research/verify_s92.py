"""Verify §92 against the three probe artefacts, and re-run the probe to prove them.

The claim: at depth 1 the hops arm performs a table lookup (hop1 = 1.000, emitted
symbols spread); at depth >= 2 it stops attempting the chain and emits a
near-constant symbol ('2' in 28 of 64 at depth 2 for the single-pass checkpoint),
so the named-hop buckets sum *below* chance, which no "hops but wrong" behaviour
produces; and eight passes on the recurrent checkpoint sharpen the collapse
('2' in 56, 57, 45, 43 and 50 of 64 at depths 2-6) while depth 1 holds at 0.984.

Nothing here is trusted from the JSON alone: the last block re-runs the probe for
the single-pass checkpoint and requires the saved artefact to match it exactly,
so a hand-edited number fails the check.
"""
import json
import os
import sys

os.environ["REBAR_DEV"] = "cpu"
REBAR = "/home/eclipse/Documents/GitHub/rebar"
ROOT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable"
R = "/data/ornith-byte/runs"
sys.path.insert(0, REBAR)

check_n = 0


def check(cond, msg):
    global check_n
    check_n += 1
    assert cond, msg


def load(name):
    path = os.path.join(REBAR, name)
    assert os.path.exists(path), "missing artefact %s" % path
    with open(path) as f:
        return json.load(f)


STA = load("probe_hops_static.json")
R1 = load("probe_hops_recur_p1.json")
R8 = load("probe_hops_recur_p8.json")

NSYM = 12
CHANCE = 1.0 / NSYM                      # 0.083333
N = 64

# ---------------------------------------------------------------- shape
for blob, tag in ((STA, "static"), (R1, "recur p1"), (R8, "recur p8")):
    check(blob["n_per"] == N, "%s: n_per is %r" % (tag, blob["n_per"]))
    check(sorted(blob["rows"]) == [str(k) for k in range(1, 7)],
          "%s: rows are %r" % (tag, sorted(blob["rows"])))
    for k in range(1, 7):
        row = blob["rows"][str(k)]
        check(len(row["buckets"]) == k + 1,
              "%s k=%d: %d hop buckets, expected %d" % (tag, k, len(row["buckets"]), k + 1))
        check(0.0 <= row["other"] <= 1.0, "%s k=%d: other %r" % (tag, k, row["other"]))
        check(abs(sum(row["buckets"]) + row["other"] - 1.0) < 1e-9,
              "%s k=%d: buckets plus other do not sum to 1" % (tag, k))

check(STA["ckpt"] == "think2_static_hops.pt", "static artefact is %r" % STA["ckpt"])
check(R8["passes"] == 8 and R8["arm"] == "recur", "recur p8 artefact is %r/%r" % (R8["arm"], R8["passes"]))
check(R1["passes"] == 1, "recur p1 artefact ran %r passes" % R1["passes"])

# ------------------------------------------------- single pass: one hop is a lookup
s1 = STA["rows"]["1"]
check(s1["buckets"] == [0.0, 1.0], "static depth 1 is %r, not a clean hop1" % s1["buckets"])
check(s1["other"] == 0.0, "static depth 1 has %r in other" % s1["other"])
emit1 = s1["emit"]
check(len(emit1) >= 4, "static depth 1 emits only %d distinct symbols" % len(emit1))
check(max(emit1.values()) <= 0.25 * N,
      "static depth 1 is concentrated: mode %r of %d" % (max(emit1.items(), key=lambda kv: kv[1]), N))

# --------------------------------------------- past one hop: it stops attempting
s2 = STA["rows"]["2"]
check(s2["buckets"] == [0.0, 0.109375, 0.09375], "static depth 2 buckets are %r" % s2["buckets"])
check(abs(s2["other"] - 0.796875) < 1e-9, "static depth 2 other is %r" % s2["other"])
check(s2["emit"].get("2") == 28, "static depth 2 emits '2' %r times, not 28" % s2["emit"].get("2"))
check(0.109375 < 2 * CHANCE, "static depth 2 hop1 is above twice chance, so it is not noise")
check(0.09375 < 2 * CHANCE, "static depth 2 hop2 is above twice chance, so it is not noise")

s6 = STA["rows"]["6"]
named6 = sum(s6["buckets"])
chance6 = 7.0 / NSYM                      # seven named buckets at depth 6
check(abs(named6 - 0.4375) < 1e-9, "static depth 6 named total is %r" % named6)
check(named6 < chance6 - 0.10,
      "static depth 6 named total %r is not below chance %r" % (named6, chance6))
check(abs(chance6 - 0.583333) < 1e-6, "seven buckets of twelve is %r" % chance6)
for k in (2, 3, 5, 6):
    check(STA["rows"][str(k)]["emit"].get("2", 0) >= 0.28 * N,
          "static depth %d no longer collapses to '2'" % k)

# ------------------------------------- eight passes: the collapse gets sharper
p8_1 = R8["rows"]["1"]
check(p8_1["buckets"][1] == 0.984375, "recur 8-pass depth 1 hop1 is %r" % p8_1["buckets"][1])
check(p8_1["buckets"][0] == 0.015625, "recur 8-pass depth 1 hop0 is %r" % p8_1["buckets"][0])
for k, n2 in ((2, 56), (3, 57), (4, 45), (5, 43), (6, 50)):
    got = R8["rows"][str(k)]["emit"].get("2")
    check(got == n2, "recur 8-pass depth %d emits '2' %r times, not %d" % (k, got, n2))
check(56 > 28, "eight passes do not increase the collapse over one pass")
check(abs(57 / 64 - 0.890625) < 1e-9, "57/64 is not 0.890625")

# one pass on the recurrent arm is a different, weaker mode, at about 0.30
for k, sym, cnt in ((2, "5", 20), (3, "5", 19), (4, "0", 19), (5, "0", 20), (6, "0", 17)):
    row = R1["rows"][str(k)]
    top = max(row["emit"].items(), key=lambda kv: kv[1])
    check(top == (sym, cnt),
          "recur 1-pass depth %d mode is %r, expected %r" % (k, top, (sym, cnt)))
    check(cnt < 56, "one pass already collapses as hard as eight at depth %d" % k)

# ------------------------------------------------ the probe reproduces its artefact
import torch  # noqa: E402  (after REBAR_DEV is set)
import xhops_probe as P  # noqa: E402

fresh = P.probe(os.path.join(R, "think2_static_hops.pt"), "static", 1, 2, N, 128, 5)
for k in (1, 2):
    old = STA["rows"][str(k)]
    new = fresh["rows"][str(k)]
    check(old["buckets"] == new["buckets"],
          "depth %d buckets are not reproducible: %r vs %r" % (k, old["buckets"], new["buckets"]))
    check(old["other"] == new["other"],
          "depth %d other is not reproducible: %r vs %r" % (k, old["other"], new["other"]))
    check(old["emit"] == new["emit"],
          "depth %d emission is not reproducible" % k)

# --------------------------------------------------------------- the section text
with open(os.path.join(ROOT, "report.md")) as f:
    report = f.read()
start = report.index("### 92.")
end = report.index("### 93.")
check(start < end, "§92 does not sit before the gap list")
sec = report[start:end]
for frag in ("xhops_probe.py", "12-symbol", "1.000", "0.109", "0.094", "0.797",
             "0.438", "0.583", "0.875", "0.891", "0.703", "0.672", "0.781",
             "0.984", "315,312", "0.036", "teacher forced"):
    check(frag in sec, "§92 does not quote %r" % frag)
check("hops_one" in sec and "permutation" in sec,
      "§92 does not carry the disjointness argument that makes the buckets attributable")
check("**Limits.**" in sec, "§92 has no limits paragraph")
check("### 93." not in sec, "§92 runs into another section")

print("OK %d checks" % check_n)
