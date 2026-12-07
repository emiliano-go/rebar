"""Verify §105: the scaling arithmetic, the ranking, and the width premise.

Three things in §105 can be checked without the queued arms.

The tournament table is arithmetic over primitives the report already measured,
so it is recomputed here from the primitives and compared against the prose — the
prose is never the source of a number.  The ranking is a weighted normalisation
that also reproduces exactly, so a re-weighted bench would be caught.

The premise of the whole sizing question is that `--d 512` really is 3.4x the
parameters of `--d 256` at the same tokens.  That is a property of the
constructor, so both models are built and counted instead of trusted.

The four arms are allowed to be missing: they are queued.  If a log exists it
must carry the width and the fact count the section quotes, which is what stops
a 20-step smoke run from being read as an arm.
"""
import json
import os
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")

from xthink import build  # noqa: E402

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


def recs(tag):
    path = f"{RUNS}/{tag}.jsonl"
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def last(tag, stage):
    got = [r for r in recs(tag) if r.get("stage") == stage]
    return got[-1] if got else None


# -- 1. primitives the section quotes ---------------------------------------
TWO_HOP = 0.438        # §90, chance 0.583
DUPLICATE = 0.469      # §93, 18 facts over 6 names, 3 entries each
SLOT = 0.484           # §94, the looked-up slot
BIND = 1.000           # §93
HOPS = 3
PER_HOP_BYTES = 54
EMIT_BYTES = 8

q_today = TWO_HOP ** 0.5
check(close(q_today, 0.662, 5e-4), "per-hop q is %.5f, section says 0.662" % q_today)
check(close(q_today ** HOPS, 0.290, 5e-4), "e2e today is %.5f, section says 0.290" % q_today ** HOPS)

# -- 2. the requirement: q that reaches 0.95 over three hops ---------------
q_need = 0.95 ** (1.0 / HOPS)
check(close(q_need, 0.983, 5e-4), "q needed is %.5f, section says 0.983" % q_need)
check(close(q_need ** HOPS, 0.95, 1e-9), "q_needed does not reproduce 0.95")
check(q_need > DUPLICATE, "the width requirement is below the measured duplicate read")
check(q_need - q_today > 0.31, "the required jump is smaller than the 0.32 the section states")

# -- 3. the curve, every cell ----------------------------------------------
CURVE = {0.6618: 0.290, 0.80: 0.512, 0.90: 0.729, 0.95: 0.857, 0.983: 0.950, 1.0: 1.000}
for q, want in CURVE.items():
    got = round(q ** HOPS, 3)
    check(close(got, want, 1.1e-3), "curve q=%.4f gives %.4f, section says %.3f" % (q, got, want))

# -- 4. the three designs --------------------------------------------------
emit = BIND ** 2 * SLOT
all_derived = SLOT ** HOPS
check(close(emit, 0.484, 5e-4), "emit e2e is %.4f, section says 0.484" % emit)
check(close(all_derived, 0.113, 5e-4), "all-derived e2e is %.4f, section says 0.113" % all_derived)
check(emit > all_derived, "emitting does not beat deriving every intermediate")

rows = {
    "d3_dedupe": {"e2e": 1.000, "dup_needed": 0.0, "bytes_read": PER_HOP_BYTES, "invariant": 1.0},
    "d2_emit": {"e2e": round(emit, 4), "dup_needed": 0.0,
                "bytes_read": HOPS * PER_HOP_BYTES + HOPS * EMIT_BYTES, "invariant": 0.0},
    "d1_scale": {"e2e": round(q_today ** HOPS, 4), "dup_needed": round(q_need, 3),
                 "bytes_read": HOPS * PER_HOP_BYTES, "invariant": 0.0},
}
check(rows["d2_emit"]["bytes_read"] == 186, "emit reads %d B, section says 186" % rows["d2_emit"]["bytes_read"])
check(rows["d1_scale"]["bytes_read"] == 162, "scale reads %d B, section says 162" % rows["d1_scale"]["bytes_read"])
check(rows["d3_dedupe"]["bytes_read"] == 54, "dedupe reads %d B, section says 54" % rows["d3_dedupe"]["bytes_read"])

# -- 5. the weighted ranking reproduces ------------------------------------
WEIGHTS = {"e2e": (3, "max"), "dup_needed": (2, "min"), "bytes_read": (1, "min"), "invariant": (2, "max")}
span = {k: (max(r[k] for r in rows.values()) - min(r[k] for r in rows.values())) or 1.0 for k in WEIGHTS}
score = {}
for name, r in rows.items():
    s = 0.0
    for k, (w, direction) in WEIGHTS.items():
        v = (r[k] - min(x[k] for x in rows.values())) / span[k]
        s += w * (v if direction == "max" else 1.0 - v)
    score[name] = round(s, 3)
order = sorted(score, key=lambda k: -score[k])
check(order == ["d3_dedupe", "d2_emit", "d1_scale"], "ranking is %s, section says dedupe > emit > scale" % order)
for name, want in (("d3_dedupe", 8.000), ("d2_emit", 2.820), ("d1_scale", 0.182)):
    check(close(score[name], want, 1e-3), "%s scores %.3f, section says %.3f" % (name, score[name], want))

# -- 6. the width premise: count parameters --------------------------------
p256 = sum(p.numel() for p in build(128, 256, 8).parameters())
p512 = sum(p.numel() for p in build(128, 512, 8).parameters())
check(p256 == 8541952, "d=256 is %d params, §93's logs say 8541952" % p256)
ratio = p512 / p256
check(3.95 <= ratio <= 4.01, "d=512 is %.3fx params, section says 3.98x" % ratio)

# -- 7. the two cells the section compares against -------------------------
nf3 = last("xqa_nf3", "final")
if nf3 is not None:
    got = nf3["acc"]["honest"]["answer"]
    check(close(got, DUPLICATE, 2e-4),
          "log says %.4f on the duplicate cell, section says %.3f" % (got, DUPLICATE))
nf1 = last("xqa_nf1", "final")
if nf1 is not None:
    got = nf1["acc"]["honest"]["answer"]
    check(close(got, BIND, 1e-9), "the single-entry cell is not 1.000 in its log")

# -- 8. the arms agree with the recipe the section quotes ------------------
ARMS = {"qa_w512_nf1": (512, 1, 0), "qa_w512_nf3": (512, 3, 0),
        "qa_nf3_x2": (256, 3, 0), "qa_w512_d12": (512, 1, 12)}
present = 0
for tag, (d, nf, nd) in ARMS.items():
    ini = last(tag, "init")
    if ini is None:
        continue
    present += 1
    check(ini.get("d", 256) == d, "%s ran at d=%s, not %d" % (tag, ini.get("d"), d))
    check(ini.get("nfact") == nf, "%s ran at nfact=%s, not %d" % (tag, ini.get("nfact"), nf))
    check(ini.get("ndist", 0) == nd, "%s ran at ndist=%s, not %d" % (tag, ini.get("ndist"), nd))
    check(ini.get("steps") == (16000 if tag == "qa_nf3_x2" else 8000),
          "%s ran %s steps, not the quoted budget" % (tag, ini.get("steps")))

# -- 9. the section carries its own numbers --------------------------------
doc = open(REP).read()
check("### 105." in doc, "no §105 section")
for s in ("0.290", "0.484", "0.983", "0.662", "3.98×", "8.000", "2.820", "0.182",
          "3 of 100", "96 of 100", "299 of 299", "0.8B", "27B", "54", "186", "162"):
    check(s in doc, "report does not carry %r" % s)
check("G79" in doc, "the sizing question is not in the goal ledger")
check("qa_w512_nf3" in doc, "the width arm is not named")
for url in ("2611.25211", "2610.41704"):
    check(url in doc, "source %s is not cited" % url)

print("%s %d checks (%d/4 arms on disk)" % ("FAIL" if fails else "OK", n, present))
for f in fails:
    print("  -", f)
sys.exit(1 if fails else 0)
