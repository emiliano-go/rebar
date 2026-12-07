"""Verify §107: the reach cross-tab, the schedule, its control, and the noise floor.

Five things are checked without trusting the prose.

The distance attribution is re-derived from the bytes: for every episode the
position of the asked entity inside the question line and the position of the
matching place byte are found by walking the rendered text, and `meta["dist"]`
must equal their difference. If that is wrong every band in the section moves.

The band tables are re-read from the two `.out` files and re-summed: 2,048 rows
per arm per mode, and the values quoted for each band must match.

The training trajectories are re-read from the `jsonl` logs at every checkpoint,
and the two claims that carry the mechanism are asserted directly — the staged
arm is *below* its own question-free score during the first stage and separates
from it during the second.

The control is asserted as a negative: the arm staged from the wall reads the
same as the fixed-width arm and its honest column tracks its absent column at
every checkpoint.

The reproducibility claim is re-read from the `xdet.py` lines, including the
part that is backwards — the default path is bitwise identical and the
deterministic-algorithm flag is not.
"""
import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

import numpy as np  # noqa: E402
import xqa  # noqa: E402
from xqa import ENTS, MARK_A, TEMPLATES, episode  # noqa: E402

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


def curve(tag):
    out = []
    try:
        for line in open("%s/%s.jsonl" % (RUNS, tag)):
            r = json.loads(line)
            if r.get("stage") == "eval":
                out.append(r)
    except FileNotFoundError:
        return []
    return out


def bands(path):
    """{(ckpt, mode): {"overall": v, "n": rows, "bands": {(lo, hi): (n, acc)}}}"""
    got = {}
    key = None
    try:
        lines = open(path).read().splitlines()
    except FileNotFoundError:
        return got
    for line in lines:
        if line.startswith("ckpt "):
            f = line.split()
            ck, mode, overall, rows = f[1], None, None, None
            for tok in f:
                if tok.startswith("mode="):
                    mode = tok[5:]
                elif tok.startswith("overall="):
                    overall = float(tok[8:])
                elif tok.startswith("rows="):
                    rows = int(tok[5:])
            key = (ck, mode)
            got[key] = {"overall": overall, "n": rows, "bands": {}}
        elif key and "-" in line and line.strip()[:1].isdigit():
            f = line.split()
            if len(f) == 3 and f[2] != "-":
                lo, hi = f[0].split("-")
                got[key]["bands"][(int(lo), int(hi))] = (int(f[1]), float(f[2]))
    return got


B = bands("%s/qa_crosstab.out" % RUNS)
B.update(bands("%s/qa_ann_read.out" % RUNS))

# 1. distance attribution, re-derived from the rendered bytes
for ndist in (0, 6, 12, 18):
    xqa.NFACT, xqa.NDIST = 1, ndist
    rng = np.random.default_rng(7)
    for i in range(40):
        txt, apos, _ss, _sl, m = episode(rng, 0, "honest")
        asked = m["asked"]
        ai = txt.rfind(bytes([MARK_A]))
        q = TEMPLATES[m["tpl"]] % ENTS[asked:asked + 1]
        q_start = ai - len(q)          # the question is the last thing before the answer
        check(txt[q_start:ai] == q, "episode %d: question is not where it should be" % i)
        q_ent = q_start + q.index(ENTS[asked:asked + 1])
        # the matching place byte: last fact line whose first byte is `asked`,
        # scanned only over the fact block so the question line cannot be one
        pos = -1
        start = 1
        while start < q_start:
            end = txt.index(b"\n", start)
            if txt[start:start + 1] == ENTS[asked:asked + 1]:
                pos = start + 1
            start = end + 1
        check(pos > 0, "ndist=%d episode %d has no line for the asked entity" % (ndist, i))
        check(m["dist"] == q_ent - pos,
              "ndist=%d episode %d dist %d != measured %d" % (ndist, i, m["dist"], q_ent - pos))
        check(m["dist"] > 0, "ndist=%d episode %d dist not positive" % (ndist, i))

# 2. absent has no query, so it must not claim a distance
xqa.NFACT, xqa.NDIST = 1, 12
rng = np.random.default_rng(7)
for i in range(20):
    _t, _a, _s, _l, m = episode(rng, 0, "absent")
    check(m["dist"] == -1, "absent episode %d carries dist %d" % (i, m["dist"]))

# 3. the cross-tab: every arm quoted, both columns, 2,048 rows each
QUOTED = {
    ("qa_d0b.pt", "honest"): 1.0000, ("qa_d0b.pt", "absent"): 0.3496,
    ("qa_d6b.pt", "honest"): 0.4194, ("qa_d6b.pt", "absent"): 0.4116,
    ("qa_d12_s1.pt", "honest"): 0.4185, ("qa_d12_s1.pt", "absent"): 0.3965,
    ("qa_d18b.pt", "honest"): 0.5229, ("qa_d18b.pt", "absent"): 0.3706,
    ("qa_d12_rq.pt", "honest"): 0.4780, ("qa_d12_rq.pt", "absent"): 0.3838,
    ("qa_d12_lr1.pt", "honest"): 0.3013, ("qa_d12_lr1.pt", "absent"): 0.2847,
    ("qa_d12_lr06.pt", "honest"): 0.4116, ("qa_d12_lr06.pt", "absent"): 0.3999,
    ("qa_d12_ann.pt", "honest"): 1.0000, ("qa_d12_ann.pt", "absent"): 0.2905,
    ("qa_ann_s1.pt", "honest"): 1.0000, ("qa_ann_s1.pt", "absent"): 0.3037,
    ("qa_ann24.pt", "honest"): 1.0000, ("qa_ann24.pt", "absent"): 0.3228,
    ("qa_ctl_start6.pt", "honest"): 0.4126, ("qa_ctl_start6.pt", "absent"): 0.4023,
}
for (ck, mode), want in QUOTED.items():
    got = B.get((ck, mode))
    check(got is not None, "no high-resolution read for %s %s" % (ck, mode))
    if got is None:
        continue
    check(close(got["overall"], want, 1e-4),
          "%s %s reads %.4f, quoted %.4f" % (ck, mode, got["overall"], want))
    check(got["n"] == 2048, "%s %s read on %d rows not 2048" % (ck, mode, got["n"]))

# 4. the reach cross-tab, band by band
REACH = {
    ("qa_d0b.pt", (4, 7)): (168, 1.0000), ("qa_d0b.pt", (8, 15)): (1032, 1.0000),
    ("qa_d0b.pt", (16, 23)): (689, 1.0000), ("qa_d0b.pt", (24, 31)): (159, 1.0000),
    ("qa_d6b.pt", (4, 7)): (94, 0.6383), ("qa_d6b.pt", (8, 15)): (513, 0.5146),
    ("qa_d6b.pt", (16, 23)): (420, 0.3905), ("qa_d6b.pt", (24, 31)): (399, 0.3559),
    ("qa_d6b.pt", (32, 39)): (484, 0.3636), ("qa_d6b.pt", (40, 999999)): (138, 0.3841),
    ("qa_d12_s1.pt", (4, 7)): (53, 0.7358), ("qa_d12_s1.pt", (8, 15)): (336, 0.5268),
    ("qa_d12_s1.pt", (16, 23)): (278, 0.3849), ("qa_d12_s1.pt", (24, 31)): (283, 0.3640),
    ("qa_d12_s1.pt", (32, 39)): (345, 0.3913), ("qa_d12_s1.pt", (40, 999999)): (753, 0.3931),
    ("qa_d18b.pt", (4, 7)): (47, 0.7660), ("qa_d18b.pt", (40, 999999)): (1026, 0.4883),
    ("qa_d12_ann.pt", (4, 7)): (53, 1.0000), ("qa_d12_ann.pt", (8, 15)): (336, 1.0000),
    ("qa_d12_ann.pt", (16, 23)): (278, 1.0000), ("qa_d12_ann.pt", (24, 31)): (283, 1.0000),
    ("qa_d12_ann.pt", (32, 39)): (345, 1.0000), ("qa_d12_ann.pt", (40, 999999)): (753, 1.0000),
    ("qa_ctl_start6.pt", (4, 7)): (53, 0.6792),
    ("qa_ctl_start6.pt", (8, 15)): (336, 0.4970),
    ("qa_ctl_start6.pt", (16, 23)): (278, 0.4065),
    ("qa_ctl_start6.pt", (24, 31)): (283, 0.3675),
    ("qa_ctl_start6.pt", (32, 39)): (345, 0.4116),
    ("qa_ctl_start6.pt", (40, 999999)): (753, 0.3758),
}
for (ck, b), (want_n, want_acc) in REACH.items():
    rec = B.get((ck, "honest"))
    check(rec is not None, "no bands for %s" % ck)
    if rec is None:
        continue
    got = rec["bands"].get(b)
    check(got is not None, "%s has no band %s" % (ck, b))
    if got is None:
        continue
    check(got[0] == want_n, "%s band %s has %d rows, quoted %d" % (ck, b, got[0], want_n))
    check(close(got[1], want_acc, 1e-4),
          "%s band %s reads %.4f, quoted %.4f" % (ck, b, got[1], want_acc))

# 5. the claim that the bands of a failing arm cover the near band at 1.000
d6 = B[("qa_d6b.pt", "honest")]["bands"]
check(d6[(4, 7)][1] < 0.80, "12 names must not read the adjacent band clean")
check(d6[(8, 15)][1] < 0.60, "12 names must not read the near band clean")
d0 = B[("qa_d0b.pt", "honest")]["bands"]
check(d0[(4, 7)][1] == 1.0, "6 names must read the adjacent band clean")
check(d0[(8, 15)][1] == 1.0, "6 names must read the near band clean")
check(d0[(8, 15)][0] > 500, "the six-name near band must have rows to speak of")
check((32, 39) not in d0 and (40, 999999) not in d0,
      "the six-name rung cannot have rows past 31 bytes")
ann = B[("qa_d12_ann.pt", "honest")]["bands"]
check(ann[(40, 999999)][0] == 753 and ann[(40, 999999)][1] == 1.0,
      "the staged arm must read the 40+ band clean on 753 rows")
check(sum(v[0] for v in ann.values()) == 2048,
      "the staged arm's bands must cover all 2048 rows")
for ck in ("qa_d0b.pt", "qa_d6b.pt", "qa_d12_s1.pt", "qa_d18b.pt", "qa_ctl_start6.pt"):
    tot = sum(v[0] for v in B[(ck, "honest")]["bands"].values())
    check(tot == 2048, "%s bands must cover all 2048 rows, cover %d" % (ck, tot))

# 6. the trajectories
for tag, want in (("qa_d12_ann", {2000: (0.2031, 0.2188), 4000: (0.6406, 0.2188),
                                 6000: (1.0000, 0.2344), 8000: (1.0000, 0.2188)}),
                  ("qa_ann24", {2000: (0.2500, 0.2188), 4000: (0.5312, 0.2812),
                                6000: (1.0000, 0.3125), 8000: (1.0000, 0.3125)})):
    cv = {r["step"]: r for r in curve(tag)}
    check(len(cv) == 5, "%s must carry four evals and the step-0 row, got %d" % (tag, len(cv)))
    for step, (h, ab) in want.items():
        check(step in cv, "%s has no eval at step %d" % (tag, step))
        if step not in cv:
            continue
        check(close(cv[step]["acc_honest"]["answer"], h),
              "%s step %d honest %.4f, quoted %.4f"
              % (tag, step, cv[step]["acc_honest"]["answer"], h))
        check(close(cv[step]["acc_absent"]["answer"], ab),
              "%s step %d absent %.4f, quoted %.4f"
              % (tag, step, cv[step]["acc_absent"]["answer"], ab))

# 7. the mechanism: below its own question-free score first, separated after
a = {r["step"]: r for r in curve("qa_d12_ann")}
check(a[2000]["acc_honest"]["answer"] < a[2000]["acc_absent"]["answer"],
      "the first stage must not beat the question-free score")
check(a[4000]["acc_honest"]["answer"] > a[4000]["acc_absent"]["answer"] + 0.30,
      "the second stage must separate from the question-free score")
check(a[8000]["acc_honest"]["answer"] == 1.0, "the staged arm must finish clean")
# and the question-free column must not move while that happens
ab = [a[s]["acc_absent"]["answer"] for s in (2000, 4000, 6000, 8000)]
check(max(ab) - min(ab) < 0.03, "the question-free column moved: %s" % (ab,))

# 8. the control: staged from the wall, and it tracks its own absent column
c = {r["step"]: r for r in curve("qa_ctl_start6")}
check(len(c) == 5, "the control must carry four evals and the step-0 row")
for step in (2000, 4000, 6000, 8000):
    check(abs(c[step]["acc_honest"]["answer"] - c[step]["acc_absent"]["answer"]) < 0.07,
          "control step %d honest and absent must stay together" % step)
check(c[8000]["acc_honest"]["answer"] < 0.60, "the control must not clear the wall")
check(close(c[8000]["acc_honest"]["answer"], 0.4375, 1e-4),
      "the control's final honest moved")
# the control's staged widths were 12 -> 15 -> 18, so it never visits a
# question-free-proof stage; that is the mechanism claim being measured
check(close(c[8000]["acc_absent"]["answer"], 0.3906, 1e-4),
      "the control's final absent moved")

# 9. the two arms that did not move it
rq, lr1, lr06 = curve("qa_d12_rq"), curve("qa_d12_lr1"), curve("qa_d12_lr06")
check(len(rq) > 0 and rq[-1]["acc_honest"]["answer"] < 0.60,
      "the requery arm must stay under the wall")
check(lr1[-1]["acc_honest"]["answer"] < 0.40, "the 3.3x lr arm must be worse")
check(abs(lr06[-1]["acc_honest"]["answer"] - 0.4062) < 5e-4,
      "the 2x lr arm's final moved")
check(final("qa_d12_lr1") is not None and final("qa_d12_lr1")["lr0"] == 1e-3,
      "the lr arm must record the lr it ran at")

# 10. reproducibility, including the part that is backwards
det = open("%s/qa_annqueue.log" % RUNS).read()
check("dev=cuda det=0" in det and "bitwise=True" in det,
      "the default path must be recorded as bitwise identical")
check("dev=cuda det=1" in det and "2.333e-03" in det,
      "the deterministic flag must be recorded as differing by 2.3e-3")
check("non-deterministic algorithm" in det,
      "the attention-backward warning must be in the log")
src_det = open("%s/xdet.py" % REBAR).read()
check("use_deterministic_algorithms" in src_det, "xdet must drive the flag")
check(src_det.count("once(") >= 3, "xdet must train twice and compare")

# 11. the same config landing in three places is what sets the noise floor
d18 = curve("qa_d18b")
check(len(d18) > 0 and close(d18[-1]["acc_honest"]["answer"], 0.4531),
      "the 24-name rerun's own final moved")
check(close(B[("qa_d18b.pt", "honest")]["overall"], 0.5229),
      "the 24-name rerun at 2048 draws moved")
check(abs(0.5229 - 0.3706 - 0.1523) < 1e-3,
      "the 24-name gap at 2048 draws must be 0.1523")

# 12. the correction to §106 is numerically justified
old_gap = 0.3594 - 0.3438
check(abs(old_gap - 0.0156) < 1e-4, "the 64-row 24-name gap must be 0.0156")
new_gap = 0.5229 - 0.3706
check(new_gap > 5 * old_gap, "the 2048-draw gap must be far larger than the 64-row one")

# 13. the flags and the stage arithmetic exist in the code
src = open("%s/xqa.py" % REBAR).read()
check('"--anneal"' in src and '"--anneal_start"' in src,
      "xqa must carry both schedule flags")
check("mid = (a.anneal_start + a.ndistractor) // 2" in src,
      "the middle stage must be the midpoint of start and target")
check("NDIST = (a.anneal_start, mid, a.ndistractor)[stage]" in src,
      "the three stages must be start, midpoint, target")
check("stage = 0 if step <= a.steps / 3 else (1 if step <= 2 * a.steps / 3 else 2)" in src,
      "the stage boundaries must be the thirds of the run")
check('"dist"' in src, "episode must return a distance")
check("by_dist" in src, "evaluate must be able to bucket by distance")
check("def eval_all" in src, "evals must be pinned to the target width")

# 14. the prose the numbers are attached to
doc = open(REP).read()
for phrase in ("### 107. The 18-name wall is a solution the run settles into",
               "The failing arm fails even when the line is adjacent",
               "one stage in which the question-free answer cannot win",
               "2,048 draws or more",
               "8.5 M parameters",
               "- **G80** (open, posed by §107)"):
    check(phrase in doc, "the section must carry %r" % phrase)
check("0.1523" in doc, "the correction to §106 must be stated with its number")

print("%d checks, %d failed" % (n, len(fails)))
for f in fails[:25]:
    print("  FAIL:", f)
sys.exit(1 if fails else 0)
