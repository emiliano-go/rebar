"""Verify §108: the supervision asymmetry, the two tables, the staircase, the
recurrent null, the probe buckets, and the causality claim.

Six things are checked without trusting the prose.

The supervision asymmetry is re-derived from the training mask. A batch is drawn
for each depth and the number of marked positions is counted. This is the
load-bearing measurement of the whole section: if `hops` marked more than one
position at depth 6 the explanation collapses, so it is counted, not quoted.

The two per-depth tables are re-read from the persisted read files, so the
numbers in the section are the numbers the tools printed rather than numbers
retyped from a terminal.

The staircase is re-read from the emit log and asserted as an *order*: each
depth stays at chance until the one below it is solid, and stays up afterwards.
The plain arm is asserted as the negative, since a claim about a staircase is
only worth something if the comparison arm has none.

The recurrent null is re-read from the hop log at its final checkpoint: the
claim is that every pass count reads depth 2 near 1.0 and depths 3 to 6 at
chance, which is what makes looping a non-answer.

The probe buckets are re-read from the four probe files and asserted to be
hop-1 dominated at every depth of three and above. That is the claim that the
model performs exactly one read, and it is the mechanism, not a restatement of
the accuracy.

Causality is re-measured on a real checkpoint by editing one answer byte and
comparing the logits before the cursor. A leak there would make 0.9976 at depth
6 meaningless, so it is measured here rather than trusted from one earlier run.
"""
import json
import re
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import xthink2 as x  # noqa: E402

REP = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/report.md"
REBAR = "/home/eclipse/Documents/GitHub/rebar"
RUNS = "/data/ornith-byte/runs"

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def read_jsonl(path):
    out = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def evals(path):
    """{step: {pass: {depth: acc}}} from a training log."""
    out = {}
    for r in read_jsonl(path):
        if r.get("stage") != "eval" or not r.get("step"):
            continue
        acc = {int(k): {int(d): v for d, v in sub.items()}
               for k, sub in r["acc"].items()}
        out[r["step"]] = acc
    return out


# ---------------------------------------------------------------- 1. asymmetry
# The loss marks exactly one position for the single-answer task at every depth,
# and exactly k for the chain task. Counted from the mask, not from the prose.
for depth in (1, 2, 3, 4, 6):
    ids, mask, ap, pp, nan, dep = x.gen_batch(
        8, depth, np.random.default_rng(0), 128, "hops", 0, 0)
    counts = mask.sum(1).tolist()
    check(all(c == 1 for c in counts),
          "hops at depth %d must mark exactly one position, got %r"
          % (depth, counts))
    check(int(nan.max()) == 1,
          "hops at depth %d must ask for one answer byte, got %r"
          % (depth, nan.tolist()))

for depth in (1, 2, 3, 6):
    ids, mask, ap, pp, nan, dep = x.gen_batch(
        8, depth, np.random.default_rng(0), 128, "hops_emit", 0, 0)
    counts = mask.sum(1).tolist()
    check(counts == nan.tolist(),
          "hops_emit at depth %d must mark as many positions as it asks for, "
          "marks %r asks %r" % (depth, counts, nan.tolist()))
    check(max(counts) <= depth,
          "hops_emit at depth %d must never mark more than k positions" % depth)

# the per-example truth, independent of batch drawing
for depth in range(1, 7):
    _t, _a, _p, n1, _d = x.example_fixed("hops", depth, np.random.default_rng(1),
                                        0, 0, "static")
    _t, _a, _p, n2, _d = x.example_fixed("hops_emit", depth, np.random.default_rng(1),
                                        0, 0, "static")
    check(n1 == 1, "hops depth %d must carry 1 answer byte, got %d" % (depth, n1))
    check(n2 == depth,
          "hops_emit depth %d must carry %d answer bytes, got %d" % (depth, depth, n2))

# ---------------------------------------------------------------- 2. the tables
emit = open(RUNS + "/s108_emit.out").read()
plain = open(RUNS + "/s108_plain.out").read()

EMIT = {1: "1.0000", 2: "1.0000", 3: "1.0000",
        4: "0.9995", 5: "0.9995", 6: "0.9976"}
PLAIN = {1: "2048/2048", 2: "2030/2048", 3: "175/2048",
         4: "175/2048", 5: "373/2048", 6: "230/2048"}
PLAIN_ACC = {1: "1.0000", 2: "0.9912", 3: "0.0854",
             4: "0.0854", 5: "0.1821", 6: "0.1123"}

check("2048 draws per depth" in emit, "the emit read must state its draw count")
for depth, val in EMIT.items():
    row = re.search(r"depth %d\s+bytes=%d\s+all=([0-9.]+)" % (depth, depth), emit)
    check(row is not None, "the emit read must carry depth %d" % depth)
    if row:
        check(row.group(1) == val,
              "emit depth %d must read %s, read %s" % (depth, val, row.group(1)))
    # the claim that only the last byte loses anything
    if depth == 6:
        pb = re.search(r"depth 6\s+bytes=6.*per-byte\[([0-9. ]+)\]", emit)
        check(pb is not None, "the emit read must carry the depth-6 per-byte row")
        if pb:
            parts = pb.group(1).split()
            check(len(parts) == 6, "depth 6 must report six per-byte values")
            check(all(p == "1.000" for p in parts[:5]),
                  "the first five hops of a six-hop chain must be exact, got %r"
                  % (parts,))
            check(parts[5] == "0.998",
                  "the sixth hop must be the only lossy one, got %r" % (parts[5],))

for depth, frac in PLAIN.items():
    row = re.search(r"depth %d\s+%s\s+([0-9.]+)" % (depth, re.escape(frac)), plain)
    check(row is not None,
          "the plain read must carry depth %d at %s" % (depth, frac))
    if row:
        check(row.group(1) == PLAIN_ACC[depth],
              "plain depth %d must read %s, read %s"
              % (depth, PLAIN_ACC[depth], row.group(1)))

# the head-to-head: same model, same schedule, only the labels differ
for depth in (3, 6):
    e = EMIT[depth]
    p = PLAIN_ACC[depth]
    check(float(e) > float(p) + 0.8,
          "depth %d must separate the two arms by more than 0.8, got %s vs %s"
          % (depth, e, p))

# the second scratchpad seed: the result must not be one lucky run
e1 = open(RUNS + "/s108_emit_s1.out").read()
EMIT1 = {1: "1.0000", 2: "1.0000", 3: "1.0000",
         4: "1.0000", 5: "0.9995", 6: "0.9985"}
check("2048 draws per depth" in e1, "the second emit read must state its draw count")
for depth, val in EMIT1.items():
    row = re.search(r"depth %d\s+bytes=%d\s+all=([0-9.]+)" % (depth, depth), e1)
    check(row is not None, "the second emit read must carry depth %d" % depth)
    if row:
        check(row.group(1) == val,
              "emit seed 1 depth %d must read %s, read %s"
              % (depth, val, row.group(1)))
# both scratchpad seeds must land within a hair of each other at six hops
row0 = re.search(r"depth 6\s+bytes=6\s+all=([0-9.]+)", emit)
row1 = re.search(r"depth 6\s+bytes=6\s+all=([0-9.]+)", e1)
check(row0 is not None and row1 is not None,
      "both emit reads must carry a depth-6 row")
if row0 and row1:
    check(abs(float(row0.group(1)) - float(row1.group(1))) < 0.01,
          "the two scratchpad seeds must agree at six hops within 0.01, "
          "got %s and %s" % (row0.group(1), row1.group(1)))

# no schedule at all: with every hop labelled the curriculum is a crutch rather
# than a requirement, and the unscheduled arm is perfect — so the claim is
# checked as exact reads plus a trace that the training depth never varied
ns = open(RUNS + "/s108_emit_ns.out").read()
for depth in range(1, 7):
    mns = re.search(r"depth %d\s+bytes=%d\s+all=([0-9.]+)" % (depth, depth), ns)
    check(mns is not None and mns.group(1) == "1.0000",
          "the unscheduled arm must read depth %d at 1.0000" % depth)
ns_train = [json.loads(ln) for ln in open(RUNS + "/qt_emit_ns.jsonl")
            if '"train"' in ln]
ns_evals = [json.loads(ln) for ln in open(RUNS + "/qt_emit_ns.jsonl")
            if '"eval"' in ln]
check(len(ns_train) > 50, "the unscheduled arm must have a long training trace")
check(all(r["kmax_train"] == 6 for r in ns_train),
      "the unscheduled arm must train at depth 6 from the first step")
early = [r for r in ns_evals if r["step"] == 3000]
check(len(early) == 1, "the unscheduled arm must have an eval at step 3000")
for r in early:
    acc = r["acc"]
    check(min(acc[list(acc)[0]].values()) >= 0.9375,
          "the unscheduled arm must be near perfect at every depth by step "
          "3000, where the scheduled arm was still climbing")

# ten hops, written at every hop and unscheduled: the ceiling is how many hops
# the corpus marks, not the architecture — pinned as a frozen mid-run save
k10 = open(RUNS + "/s108_k10_mid.out").read()
K10 = {1: "1.0000", 2: "0.9980", 3: "0.9971", 4: "0.9941", 5: "0.9990",
       6: "0.9971", 7: "0.9795", 8: "0.9834", 9: "0.9697", 10: "0.9414"}
for depth, val in K10.items():
    mk = re.search(r"depth %d\s+bytes=%d\s+all=([0-9.]+)" % (depth, depth), k10)
    check(mk is not None and mk.group(1) == val,
          "the ten-hop read must give depth %d = %s" % (depth, val))
check("1024 draws per depth" in k10,
      "the ten-hop read must state its draw count")

# the same arm at its final checkpoint: ten hops, every byte, perfect
k10f = open(RUNS + "/s108_k10.out").read()
for depth in range(1, 11):
    mf = re.search(r"depth %d\s+bytes=%d\s+all=([0-9.]+)" % (depth, depth), k10f)
    check(mf is not None and mf.group(1) == "1.0000",
          "the final ten-hop checkpoint must read depth %d at 1.0000" % depth)
check("2048 draws per depth" in k10f,
      "the final ten-hop read must state its draw count")

# the doubled-budget control: one stage per depth, 20,000 steps, and depth 3
# still at chance — the null for "it is only undertrained"
deep = open(RUNS + "/s108_deep.out").read()
DEEP = {1: "2048/2048", 2: "2048/2048", 3: "186/2048",
        4: "186/2048", 5: "389/2048", 6: "225/2048"}
for depth, frac in DEEP.items():
    check(re.search(r"depth %d\s+%s" % (depth, re.escape(frac)), deep) is not None,
          "the doubled-budget arm must read depth %d at %s" % (depth, frac))
check(re.search(r"depth 3\s+186/2048", deep) is not None,
      "the doubled-budget arm must leave depth 3 at chance")

# the fourth seed of the plain task, which failed rather than near-missed
s4 = open(RUNS + "/s108_s4.out").read()
check(re.search(r"depth 2\s+192/2048", s4) is not None,
      "plain seed 4 must read depth 2 at 192/2048, which is chance")
check(re.search(r"depth 4\s+203/2048", s4) is not None,
      "plain seed 4 must read depth 4 at 203/2048")
check(re.search(r"depth 1\s+2048/2048", s4) is not None,
      "plain seed 4 must still solve one read")

# ------------------------------------------------------------- 3. the staircase
up = evals(RUNS + "/qr_emit_s0.jsonl")
check(len(up) == 10, "the emit arm must have ten checkpoint evals, got %d" % len(up))


def lvl(step, lev=1):
    acc = up[step]
    return acc[lev]


check(lvl(3000)[2] > 0.6,
      "depth 2 must be forming by step 3000, got %r" % (lvl(3000)[2],))
check(lvl(4000)[2] > 0.9,
      "depth 2 must be solid by step 4000, got %r" % (lvl(4000)[2],))
check(lvl(4000)[3] < 0.2,
      "depth 3 must still be at chance at step 4000, got %r" % (lvl(4000)[3],))
check(lvl(6000)[3] > 0.9,
      "depth 3 must be solid by step 6000, got %r" % (lvl(6000)[3],))
check(lvl(6000)[4] > 0.9,
      "depth 4 must be solid by step 6000, got %r" % (lvl(6000)[4],))
check(lvl(7000)[5] < 0.2,
      "depth 5 must still be at chance at step 7000, got %r" % (lvl(7000)[5],))
check(lvl(8000)[5] > 0.9,
      "depth 5 must be solid by step 8000, got %r" % (lvl(8000)[5],))
check(lvl(9000)[6] > 0.9,
      "depth 6 must be solid by step 9000, got %r" % (lvl(9000)[6],))
for lev_step in (9000, 10000):
    row = lvl(lev_step)
    check(all(row[d] == 1.0 for d in range(1, 7)),
          "every depth must read 1.0 at step %d, got %r" % (lev_step, row))

# the comparison arm has no such order: no trend, and nothing solid past depth 2
down = evals(RUNS + "/qh_ann4.jsonl")
for step in sorted(down)[2:]:
    row = down[step][1]
    worst = max(row[d] for d in (3, 4, 5, 6))
    check(worst < 0.4,
          "the plain arm must never solve a depth of three or more, "
          "step %d read %r" % (step, row))
tail = [down[s][1][6] for s in sorted(down)[3:]]
check(max(tail) - min(tail) < 0.4,
      "the plain arm's depth-6 column must not trend, got %r" % (tail,))

# --------------------------------------------------------- 4. the recurrent null
rec = evals(RUNS + "/qr_recur.jsonl")
last = rec[max(rec)]
check(sorted(last) == [1, 2, 4, 8],
      "the recurrent arm must report passes 1, 2, 4 and 8, got %r" % (sorted(last),))
for lev in (1, 2, 4, 8):
    check(last[lev][2] > 0.9,
          "pass %d must read depth 2 near 1.0, got %r" % (lev, last[lev][2]))
    check(max(last[lev][d] for d in (3, 4, 5, 6)) < 0.3,
          "pass %d must stay at chance past depth 2, got %r" % (lev, last[lev]))

rec_read = open(RUNS + "/s108_recur.out").read()
rec_blocks = {}
for m in re.finditer(r"passes (\d+)\n((?:depth \d[^\n]*\n)+)", rec_read):
    rec_blocks[int(m.group(1))] = m.group(2)
check(sorted(rec_blocks) == [1, 2, 4, 8],
      "the persisted recurrent read must carry passes 1, 2, 4 and 8, got %r"
      % (sorted(rec_blocks),))
check(re.search(r"depth 2\s+2048/2048", rec_blocks.get(1, "")) is not None,
      "the persisted recurrent read must show depth 2 at 2048/2048 on pass 1, "
      "got %r" % (rec_blocks.get(1, "")[:120],))
for lev, block in rec_blocks.items():
    row = re.search(r"depth 3\s+(\d+)/2048", block)
    check(row is not None, "pass %d must carry a depth-3 row" % lev)
    if row:
        check(int(row.group(1)) < 2048 * 0.3,
              "pass %d must stay at chance at depth 3, got %s/2048"
              % (lev, row.group(1)))

# ------------------------------------------------------------ 5. probe buckets
HOP1 = {3: 0.340, 4: 0.484, 5: 0.680, 6: 0.676}
HOPK_MAX = {3: 0.16, 4: 0.16, 5: 0.20, 6: 0.20}
for depth, want in HOP1.items():
    txt = open(RUNS + "/s108_probe_%d.out" % depth).read()
    got = re.search(r"hop 1 value :\s+\d+\s+([0-9.]+)", txt)
    check(got is not None, "the probe at depth %d must report hop 1" % depth)
    if got:
        check(abs(float(got.group(1)) - want) < 0.002,
              "probe depth %d hop 1 must read %.3f, read %s"
              % (depth, want, got.group(1)))
    check("distinct bytes emitted  : 12" in txt,
          "probe depth %d must show the model is not a constant emitter" % depth)
    # the true hop-k bucket, which is the one a composer would fill
    hk = re.search(r"hop %d value :\s+\d+\s+([0-9.]+)" % depth, txt)
    check(hk is not None, "the probe at depth %d must report hop %d" % (depth, depth))
    if hk:
        check(float(hk.group(1)) < HOPK_MAX[depth],
              "probe depth %d must not find the true answer more than %.2f of "
              "the time, read %s" % (depth, HOPK_MAX[depth], hk.group(1)))
    # hop 1 must dominate the true answer
    if hk:
        check(float(got.group(1)) > 3 * float(hk.group(1)),
              "probe depth %d must be hop-1 dominated against the true hop"
              % depth)

# ------------------------------------------------------------- 6. causality
model, ck = x.load_ckpt(RUNS + "/qr_emit_s0.pt", 128)
check(ck["task"] == "hops_emit", "the causality check must run on the chain arm")
rng = np.random.default_rng(7)
ids = torch.full((6, 128), 257, dtype=torch.long)
apx = None
for b in range(6):
    txt, ap_, _pp, _nan, _d = x.example_fixed("hops_emit", 3, rng, 0, 0, "static")
    t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
    ids[b, :len(t)] = t
    apx = ap_
ids = ids.to(x.DEV)
with torch.no_grad():
    base = x.logits_of(model, ids.clone())
pert = ids.clone()
# bump every answer byte to a different symbol
pert[:, apx:apx + 3] = (pert[:, apx:apx + 3] + 1) % 12 + ord("0")
with torch.no_grad():
    after = x.logits_of(model, pert)
diff = (base[:, :apx] - after[:, :apx]).abs().max().item()
check(diff == 0.0,
      "perturbing the chain must not move any earlier logit, moved %.3e" % diff)
# and it must move logits at or after the cursor, or the test is vacuous
moved = (base[:, apx:] - after[:, apx:]).abs().max().item()
check(moved > 1e-6,
      "perturbing the chain must move later logits, moved %.3e" % moved)

# --------------------------------------------------- 7. the corpus is not at fault
rng = np.random.default_rng(11)
tables = set()
for _ in range(400):
    txt, ap_, _pp, _nan, dep = x.example_fixed("hops_emit", 3, rng, 0, 0, "static")
    t0 = txt.index(b"T ") + 2
    tbl = txt[t0:t0 + x.NSYM]
    tables.add(bytes(tbl))
    f = [x.SYM.index(tbl[i:i + 1]) for i in range(x.NSYM)]
    check(all(f[i] != i for i in range(x.NSYM)),
          "no table may have a fixed point, found one")
check(len(tables) > 380,
      "tables must be near-distinct over 400 draws, got %d" % len(tables))
rng = np.random.default_rng(12)
counts = [0] * x.NSYM
for _ in range(1200):
    txt, ap_, _p, _n, _d = x.example_fixed("hops", 2, rng, 0, 0, "static")
    counts[x.SYM.index(txt[ap_:ap_ + 1])] += 1
mean = 1200 / x.NSYM
check(min(counts) > mean * 0.6,
      "the answer symbol must not be systematically rare, got %r" % (counts,))
check(max(counts) < mean * 1.5,
      "the answer symbol must not be systematically favoured, got %r" % (counts,))

# ---------------------------------------------------------------- 8. code pins
src = open(REBAR + "/xthink2.py").read()
chain_src = open(REBAR + "/xthink2_chain.py").read()
for phrase in ('mask[b, ap - 1: ap - 1 + n] = True',
               'if task in ("hops", "hops_emit"):',
               'choices=["hops", "add", "hops_emit"]',
               '--lr_floor',
               '--ksched',
               'def load_ckpt('):
    check(phrase in src, "xthink2.py must still carry %r" % phrase)
for phrase in ("for j in range(nan):", "gen[ar, ap + j]", "ok_all"):
    check(phrase in chain_src, "xthink2_chain.py must still carry %r" % phrase)

# ---------------------------------------------------------------- 9. the prose
doc = open(REP).read()
start = doc.index("### 108.")
body = doc[start:doc.index("\n- **G80**", start)]
for phrase in ("supervision problem, not a reach, depth or training-order "
               "problem",
               "**The loss marks one position, whatever depth is asked.**",
               "0.9976",
               "0.0854",
               "0.000e+00",
               "pass 1, 2, 4 and 8",
               "85.6%",
               "0.0833",
               "**Looping is not a substitute.**",
               "**More budget and a stage per depth do not help either.**",
               "**Two successes in four seeds**",
               "**It is not a leak.**",
               "42 passing, 0 failing, 2 deferred",
               "0.9985",
               "**The schedule is not needed, and it costs time.**",
               "1.0000 at every depth, every byte of every chain",
               "the scan wall of §107 was training order, and this wall is "
               "supervision",
               "**It does not stop at six.**",
               "0.9414 at depth ten",
               "- **G81** (open, posed by §108)"):
    check(phrase in body, "the section must carry %r" % phrase)
check(doc.count("### 108.") == 1, "the section must be inserted exactly once")

print("%d checks, %d failed" % (n, len(fails)))
for f in fails[:25]:
    print("  FAIL:", f)
sys.exit(1 if fails else 0)
