"""Verify §106: the paired ladder, the question-free bound, and the organ arms.

Four things are checked without trusting the prose.

The ladder is re-read from the four `qa_d*.jsonl` finals and the paired gap
`honest - absent` is recomputed; the claim is not that a number fell but that
the honest column and the no-question column become the same number, so that
equality is asserted directly rather than inferred from a threshold.

The bound is re-derived: `xqa_oracle.run` enumerates every answer a rule can
give without looking at the question, on the exact episodes `xqa.evaluate`
draws, so the claim "0.4375 is a context-only guess" is checked against the
best such guess rather than against 1/6.

The distance arithmetic is measured, not derived: each fact line is three bytes
including its newline, and the question's identifying byte sits at a
template-dependent offset, so `xqa_oracle.dist_stats` walks real episodes.

The organ arms are re-read from the `g77_*.jsonl` finals, and the ordering
`lean < frozen < open` at a shared seed is what makes "the organs do not pay"
a fact rather than a summary.
"""
import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

import numpy as np  # noqa: E402
import xqa  # noqa: E402
import xqa_oracle  # noqa: E402
from xqa import episode  # noqa: E402

REP = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
RUNS = "/data/ornith-byte/runs"

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def close(a, b, tol=5e-4):
    return abs(a - b) <= tol


def final(tag):
    path = "%s/%s.jsonl" % (RUNS, tag)
    rec = None
    try:
        for line in open(path):
            r = json.loads(line)
            if r.get("stage") == "final":
                rec = r
    except FileNotFoundError:
        return None
    return rec


# -- 1. the four rungs, from the logs ---------------------------------------
RUNGS = [("qa_d0", 0), ("qa_d6", 6), ("qa_d12", 12), ("qa_d18", 18)]
HONEST = [1.0, 0.4375, 0.4375, 0.3594]
ABSENT = [0.375, 0.3906, 0.4375, 0.3438]
UNSEEN = [1.0, 0.3438, 0.3906, 0.3906]
SWAP = [1.0, 0.4219, 0.4219, 0.5469]
GAP = [0.625, 0.0469, 0.0, 0.0156]

recs = []
for (tag, nd), h, a, u, s, g in zip(RUNGS, HONEST, ABSENT, UNSEEN, SWAP, GAP):
    r = final(tag)
    check(r is not None, "%s has no final record" % tag)
    if r is None:
        continue
    recs.append((tag, nd, r))
    acc = r["acc"]
    check(close(acc["honest"]["answer"], h), "%s honest %s != %s" % (tag, acc["honest"]["answer"], h))
    check(close(acc["absent"]["answer"], a), "%s absent %s != %s" % (tag, acc["absent"]["answer"], a))
    check(close(acc["unseen"]["answer"], u), "%s unseen %s != %s" % (tag, acc["unseen"]["answer"], u))
    check(close(acc["swap"]["answer"], s), "%s swap %s != %s" % (tag, acc["swap"]["answer"], s))
    # the rung is a scan ladder only if nothing else moved
    check(r["nfact"] == 1, "%s is not the single-entry rung" % tag)
    check(r["ndist"] == nd, "%s ndist %s != %s" % (tag, r["ndist"], nd))
    check(r["scratch"] == 0, "%s used a scratch block" % tag)
    check(r["params"] == 8541952, "%s params %s" % (tag, r["params"]))
    check(r["answer_bytes"] == 256000, "%s trained on %s answer bytes" % (tag, r["answer_bytes"]))
    check(not r.get("requery"), "%s is a re-query arm, not a rung" % tag)
    # the quoted gap is the difference, not a remembered figure
    check(close(acc["honest"]["answer"] - acc["absent"]["answer"], g),
          "%s honest-absent %s != %s" % (tag, acc["honest"]["answer"] - acc["absent"]["answer"], g))

# -- 2. the collapse is what is claimed: same answer with and without a query -
gaps = [h - a for h, a in zip(HONEST, ABSENT)]
check(gaps[0] > 0.5, "the six-name rung does not read the question (gap %s)" % gaps[0])
# Past 12 names the two columns are within three episodes of 64, and the
# section says "three", not "one": the 12-name gap is 3/64.
for i in (1, 2, 3):
    # The logs carry four decimal places, so a gap that is exactly 3/64 arrives
    # as 0.0469: the tolerance is the storage rounding, not a free margin.
    check(abs(gaps[i]) <= 3 / 64 + 1e-3, "rung %d gap %s is not at the floor" % (i, gaps[i]))
check(close(HONEST[2], ABSENT[2]), "the 18-name rung is not exactly level with absent")
check(max(gaps[1:]) < gaps[0] / 10, "the floor is not an order of magnitude below the six-name gap")
# raw episode counts, quoted in the section as 64/28/28/23 and 24/25/28/22
check([round(h * 64) for h in HONEST] == [64, 28, 28, 23], "honest counts %s" % [round(h * 64) for h in HONEST])
check([round(a * 64) for a in ABSENT] == [24, 25, 28, 22], "absent counts %s" % [round(a * 64) for a in ABSENT])
# swap above honest is the tell at 24 names
check(SWAP[3] > HONEST[3] + 0.1, "swap does not exceed honest at 24 names")

# -- 2b. the gap over the whole trajectory, not just the final record --------
STEPS = (2000, 4000, 6000, 8000)
# honest - absent at each eval, quoted in the section's trajectory table
TRAJ = {6: (0.109, 0.188, 0.609, 0.625),
        12: (-0.031, -0.016, -0.062, 0.047),
        18: (0.031, 0.031, 0.031, 0.0),
        24: (0.047, 0.0, 0.094, 0.016)}


def evals(tag):
    out = {}
    for line in open("%s/%s.jsonl" % (RUNS, tag)):
        r = json.loads(line)
        if r.get("stage") == "eval" and r.get("step"):
            out[r["step"]] = (r["acc_honest"]["answer"], r["acc_absent"]["answer"])
    return out


for tag, names in (("qa_d0", 6), ("qa_d6", 12), ("qa_d12", 18), ("qa_d18", 24)):
    ev = evals(tag)
    check(set(ev) == set(STEPS), "%s eval steps %s != %s" % (tag, sorted(ev), STEPS))
    got = tuple(round(ev[s][0] - ev[s][1], 4) for s in STEPS if s in ev)
    want = TRAJ[names]
    check(len(got) == 4, "%s produced %d evals" % (tag, len(got)))
    check(all(close(g, w, 1e-3) for g, w in zip(got, want)),
          "%s trajectory %s != %s" % (tag, got, want))
    if names == 6:
        # the one rung where training teaches the bind
        check(got[-1] - got[0] > 0.5, "the six-name gap does not grow with training")
        check(got[-1] > 0.6, "the six-name gap does not reach 0.6")
    else:
        # and the three where it never does
        check(max(abs(g) for g in got) <= 6 / 64 + 1e-3,
              "%s has a gap above six episodes" % tag)
        check(min(got) < 0, "%s never has honest below absent" % tag) if names == 12 else None

# -- 3. the bound: the best answer that never looks at the question ----------
BEST = {0: ("line4", 0.5156), 6: ("modal", 0.3438), 12: ("line4", 0.2969), 18: ("line10", 0.3125)}
CONST3 = {0: 0.1094, 6: 0.1562, 12: 0.2344, 18: 0.1562}
MARGIN = {0: 0.484, 6: 0.094, 12: 0.141, 18: 0.047}
bounds = {}
for nd, (rule, acc) in BEST.items():
    got = xqa_oracle.run(nd)
    b = got["honest"]
    bounds[nd] = b["best_acc"]
    check(b["best_rule"] == rule, "ndist %d best rule %s != %s" % (nd, b["best_rule"], rule))
    check(close(b["best_acc"], acc), "ndist %d best acc %s != %s" % (nd, b["best_acc"], acc))
    check(close(b["acc"]["const3"], CONST3[nd]), "ndist %d const3 %s != %s" % (nd, b["acc"]["const3"], CONST3[nd]))
    # the paired control renders the same episodes, so the histograms must match
    check(got["absent"]["ans_hist"] == b["ans_hist"],
          "ndist %d: absent is not the same episodes as honest" % nd)
    check(got["absent"]["best_acc"] == b["best_acc"],
          "ndist %d: the best question-free rule differs between the two modes" % nd)

# the margin over the bound, which is the reading the section makes
for i, nd in enumerate((0, 6, 12, 18)):
    m = round(HONEST[i] - bounds[nd], 3)
    check(close(m, MARGIN[nd], 1e-3), "ndist %d margin %s != %s" % (nd, m, MARGIN[nd]))
check(MARGIN[0] > 0.4, "the six-name rung is not well clear of the bound")
# After the first step the margin sits in a band rather than falling: the
# section says 0.05-0.14 and the three values are 0.094, 0.141 and 0.047.
band = [MARGIN[6], MARGIN[12], MARGIN[18]]
check(min(band) >= 0.04 and max(band) <= 0.15, "the post-collapse band is %s" % band)
check(max(band) < MARGIN[0] / 3, "the band is not far below the six-name margin")
check(HONEST[0] - bounds[0] > 0.4, "the six-name rung is not well clear of the bound")

# -- 4. the distance the question has to reach ------------------------------
DIST = {0: (14.59, 15, 27), 6: (25.55, 24, 45), 12: (34.39, 35, 63), 18: (43.11, 41, 77)}
for nd, (mean, med, mx) in DIST.items():
    d = xqa_oracle.dist_stats(nd)
    check(d["n"] == 64, "ndist %d dist n %s" % (nd, d["n"]))
    check(close(d["mean"], mean, 0.01), "ndist %d mean %s != %s" % (nd, d["mean"], mean))
    check(d["median"] == med, "ndist %d median %s != %s" % (nd, d["median"], med))
    check(d["max"] == mx, "ndist %d max %s != %s" % (nd, d["max"], mx))
# the ordering the section leans on: passing rung inside the reach band,
# failing rungs at or past it
check(DIST[0][0] < 32, "the passing rung is not inside the 16-32 B reach band")
check(DIST[12][0] > 32, "the 18-name rung is not past the reach band")
check(DIST[18][0] > 39, "the 24-name rung is not past the measured 39-byte read")

# -- 5. the re-query layout is what the section says it is -------------------
src = open("/home/eclipse/Documents/GitHub/rebar/xqa.py").read()
check('"--requery"' in src, "xqa.py has no --requery flag")
check('type=int, default=0' in src.split('"--requery"')[1][:80], "--requery is not off by default")
check("REQUERY = 0" in src, "REQUERY does not default to zero")

xqa.NDIST = 12
xqa.NFACT = 1
for mode in ("honest", "unseen", "swap", "absent"):
    xqa.REQUERY = 0
    rng = np.random.default_rng(5)
    plain = episode(rng, 0, mode)[0]
    xqa.REQUERY = 1
    rng = np.random.default_rng(5)
    txt = episode(rng, 0, mode)[0]
    if mode == "absent":
        check(txt == plain, "absent gained bytes under --requery")
        continue
    # the question is appended a second time immediately before MARK_A
    qlen = len(txt) - len(plain)
    check(qlen > 0, "%s did not gain the question under --requery" % mode)
    check(txt[:-3 - qlen] == plain[:-3], "%s body changed under --requery" % mode)
    q = txt[-3 - qlen:-3]
    check(txt[-3 - 2 * qlen:-3 - qlen] == q, "%s question is not doubled" % mode)
xqa.REQUERY = 0

# -- 6. the organ arms ------------------------------------------------------
G77 = {"lean_s0": 1.0138, "lean_s1": 0.9778, "lean_s2": 1.0129,
       "open_s0": 1.4004, "open_s1": 1.4338, "open_s2": 1.4216,
       "frozen_s0": 1.2085}
for tag, val in G77.items():
    r = final("g77_" + tag)
    check(r is not None, "g77_%s has no final record" % tag)
    if r is None:
        continue
    check(close(r["val_ce"], val), "g77_%s val_ce %s != %s" % (tag, r["val_ce"], val))
    check(r["step"] == 1200, "g77_%s is not a full 1200-step arm" % tag)
    check(close(r["mb_seen"], 19.7, 0.05), "g77_%s saw %s MB, not the matched 19.7" % (tag, r["mb_seen"]))
lean = [G77["lean_s%d" % i] for i in range(3)]
opn = [G77["open_s%d" % i] for i in range(3)]
check(close(sum(lean) / 3, 1.0015, 1e-4), "lean mean %s" % (sum(lean) / 3))
check(close(sum(opn) / 3, 1.4186, 1e-4), "open mean %s" % (sum(opn) / 3))
check(lean[0] < G77["frozen_s0"] < opn[0], "lean < frozen < open does not hold at seed 0")
check(close(G77["frozen_s0"] - opn[0], -0.1919, 1e-3), "frozen - open is not -0.1919")
check(close(opn[0] - lean[0], 0.3866, 1e-3), "open - lean is not +0.3866")
check(min(lean + opn + [G77["frozen_s0"]]) in lean, "an organ arm beats the no-organ arm")

# -- 6b. the width control that fired its own falsifier ---------------------
w = final("qa_w512_nf1")
check(w is not None, "qa_w512_nf1 has no final record")
if w is not None:
    check(w["params"] == 33991680, "w512_nf1 params %s is not the 3.98x model" % w["params"])
    check(w["ndist"] == 0 and w["nfact"] == 1, "w512_nf1 is not the six-name rung")
    check(w["answer_bytes"] == 256000, "w512_nf1 trained on %s bytes" % w["answer_bytes"])
    check(close(w["acc"]["honest"]["answer"], 0.6094), "w512_nf1 honest %s" % w["acc"]["honest"]["answer"])
    check(close(w["acc"]["absent"]["answer"], 0.4375), "w512_nf1 absent %s" % w["acc"]["absent"]["answer"])
    # the falsifier: the control does NOT reach the 1.000 the small model reads
    check(w["acc"]["honest"]["answer"] < 1.0, "the control reached 1.000, so the falsifier did not fire")
    check(w["acc"]["honest"]["answer"] < 1.0 - 0.3, "the control is not far enough below 1.000 to matter")
    # and it still uses the question, unlike the long rungs
    gap = w["acc"]["honest"]["answer"] - w["acc"]["absent"]["answer"]
    check(close(gap, 0.1719, 1e-3), "w512_nf1 gap %s" % gap)
    check(gap > 0.15, "the wide control shows no question use at all")
    # the wide model is slower per byte, which is the cost side of the row
    check(w["elapsed_s"] > 600, "w512_nf1 finished in %s s, not the slower wide-model time" % w["elapsed_s"])

# -- 7. the section carries its own numbers ---------------------------------
doc = open(REP).read()
check("### 106." in doc, "no §106 section")
for s in ("0.625", "0.0469", "0.0156", "0.5156", "0.3438", "0.2969", "0.3125", "0.6094", "0.5469",
          "14.6", "34.4", "43.1", "0.5469", "1.0015", "1.4186", "1.2085", "0.1919",
          "0.3866", "requery", "qa_d12_s1"):
    check(s in doc, "report does not carry %r" % s)
check("G77** (closed by §106" in doc, "G77 is not closed in the ledger")
check("G78** (closed by §106" in doc, "G78 is not closed in the ledger")
for src_id in ("effective-context-engineering-for-ai-agents", "2505.05410",
               "illusion-of-thinking", "BitterLesson", "2310.08560"):
    check(src_id in doc, "source %s is not cited" % src_id)

print("%s %d checks (%d rungs, %d organ arms)" % ("FAIL" if fails else "OK", n,
                                                  len(recs), len(G77)))
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
