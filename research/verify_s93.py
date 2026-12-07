"""Checks section 93 against the run logs and the corpus checker.

Every number quoted in section 93 is read back here, either from the per-arm
jsonl or recomputed. The corpus checker is re-run so the section's claim that
the leak was fixed cannot drift from the code.

Run: REBAR_DEV=cpu python verify_s93.py
"""

import json
import os
import subprocess
import sys

R = "/data/ornith-byte/runs"
REBAR = "/home/eclipse/Documents/GitHub/rebar"
REPORT = os.path.join(os.path.dirname(REBAR), "report.md")
PY = sys.executable

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def recs(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def final(path):
    r = [x for x in recs(path) if x["stage"] == "final"]
    assert len(r) == 1, "%s has %d final records" % (path, len(r))
    return r[0]


def main():
    with open(REPORT) as f:
        report = f.read()
    sec = report[report.index("### 93."):report.index("### 94.")]

    # floors, computed not copied
    info = 1 / 6
    fixed = 1 / 6 + (5 / 6) * (1 / 6)
    check(abs(info - 0.16667) < 1e-4, "informationless floor arithmetic")
    check(abs(fixed - 0.30556) < 1e-4, "fixed-entity floor arithmetic")

    # rung one: the positive result
    f1 = final(os.path.join(R, "xqa_nf1.jsonl"))
    acc = f1["acc"]
    check(acc["honest"]["answer"] == 1.0, "nf1 honest is not 1.000")
    check(acc["unseen"]["answer"] == 1.0, "nf1 unseen is not 1.000")
    check(acc["swap"]["answer"] == 1.0, "nf1 swap is not 1.000")
    check(acc["absent"]["answer"] == 0.375, "nf1 absent is not 0.375")
    check(f1["answer_bytes"] == 256000, "nf1 supervised bytes")
    check(f1["elapsed_s"] == 260.8, "nf1 elapsed")
    check(f1["params"] == 8541952, "nf1 parameter count")
    check(all(v["answer"] == 0.0 for v in f1["init"].values()),
          "nf1 did not start at zero")
    check(acc["absent"]["answer"] - fixed < 0.10,
          "absent is more than 0.10 above the fixed-entity floor")

    # rung two: the null at 18 facts
    f2 = final(os.path.join(R, "xqa_ans.jsonl"))
    a2 = f2["acc"]
    check(a2["honest"]["answer"] == 0.4062, "18-fact honest")
    check(a2["unseen"]["answer"] == 0.4844, "18-fact unseen")
    check(a2["swap"]["answer"] == 0.5312, "18-fact swap")
    check(a2["absent"]["answer"] == 0.25, "18-fact absent")
    check(f2["answer_bytes"] == 256000, "18-fact supervised bytes")
    check(f2["elapsed_s"] == 259.5, "18-fact elapsed")
    check(max(a2[m]["answer"] for m in a2) - fixed < 0.25,
          "a mode is far above the fixed-entity floor: the null is weaker than stated")

    # the pre-fix scratch number: the list was at chance
    f3 = final(os.path.join(R, "xqa_scr.jsonl"))
    check(abs(f3["acc"]["honest"]["scratch"] - info) < 0.02,
          "pre-fix scratch is not at chance")
    check(f3["acc"]["absent"]["answer"] >= 0.98,
          "pre-fix evaluator did not show the vacuous answer column")

    # the re-run with the fixed evaluator: the list never leaves chance
    f4 = final(os.path.join(R, "xqa_scr2.jsonl"))
    for m in ("honest", "unseen", "swap", "absent"):
        v = f4["acc"][m]["scratch"]
        check(abs(v - info) <= 0.06,
              "scratch %s is %.4f, not near chance %.4f" % (m, v, info))
    check(f4["acc"]["honest"]["scratch"] == 0.1562, "scr2 honest scratch")
    check(f4["acc"]["swap"]["scratch"] == 0.2188, "scr2 swap scratch")
    check(f4["acc"]["absent"]["scratch"] == 0.1406, "scr2 absent scratch")
    check(f4["answer_bytes"] == 512103, "scr2 supervised bytes")
    check(f4["scratch"] == 1, "scr2 did not run the scratch arm")

    # the corpus checker still passes, which is what the leak claim rests on
    env = dict(os.environ, REBAR_DEV="cpu")
    out = subprocess.run([PY, os.path.join(REBAR, "xqa_check.py")], env=env,
                         capture_output=True, text=True, timeout=600)
    check(out.returncode == 0, "xqa_check failed: %s" % out.stdout.strip()[-200:])
    check("OK 56341 checks" in out.stdout,
          "xqa_check count changed: %s" % out.stdout.strip())

    # what the section says
    for q in ("### 93.", "1.000", "0.375", "0.406", "0.484", "0.531", "0.250",
              "0.1719", "0.3056", "56,341", "0.109", "260.8", "256,000",
              "18 facts", "Six entities", "G74", "0.1562", "0.2188", "0.1406", "512,103", "closed"):
        check(q in sec, "section does not quote %r" % q)
    check("1.0 on the absent control" in sec,
          "section does not record the absent-control leak")
    check("vacuous" in sec, "section does not record the scratch evaluator bug")

    # ---- the ladder: one, two and three moves per entity ----------------
    def final_of(name):
        recs = [json.loads(l) for l in open(os.path.join(R, name + ".jsonl"))
                if l.strip()]
        got = [r for r in recs if r["stage"] == "final"]
        assert len(got) == 1, "%s has %d finals" % (name, len(got))
        return got[0]

    for name, want in (("xqa_nf2", {"honest": 0.375, "unseen": 0.3906,
                                    "swap": 0.4219, "absent": 0.3125}),
                       ("xqa_nf3", {"honest": 0.4688, "unseen": 0.4688,
                                    "swap": 0.5312, "absent": 0.3906})):
        d = final_of(name)
        check(d["answer_bytes"] == 256000, "%s answer_bytes is %s"
              % (name, d["answer_bytes"]))
        for mode, v in want.items():
            check(abs(d["acc"][mode]["answer"] - v) < 5e-4,
                  "%s %s is %s, section quotes %s"
                  % (name, mode, d["acc"][mode]["answer"], v))

    # one move is the only cell that separates; two already does not
    check(final_of("xqa_nf1")["acc"]["honest"]["answer"] == 1.0,
          "nf1 honest is no longer 1.000")
    for name in ("xqa_nf2", "xqa_nf3"):
        d = final_of(name)
        vals = [d["acc"][m]["answer"] for m in ("honest", "unseen", "swap", "absent")]
        check(max(vals) < 0.60, "%s separates from the floor, so the wall is not at 2" % name)
        check(max(vals) - min(vals) < 0.25,
              "%s modes spread more than a quarter, so it is not a null" % name)

    # the section's arithmetic and its claim about where the break is
    floor = 1.0 / 6.0 + (5.0 / 6.0) * (1.0 / 6.0)
    check(abs(floor - 0.3056) < 5e-4, "fixed-entity floor is %.4f" % floor)
    for q in ("0.375", "0.391", "0.422", "0.469", "0.531", "0.3056",
              "6, 12 and 18 facts", "a second occurrence"):
        check(q in sec, "section does not quote/claim %r" % q)

    if fails:
        print("FAILED %d of %d checks" % (len(fails), n))
        for f in fails[:20]:
            print("  -", f)
        return 1
    print("OK %d checks" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
