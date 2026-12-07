"""Verifier for report section 94 (xgloss.py, sentence answers).

Every number in the section is read back from the run log or recomputed, and
the corpus is re-checked by running its own independent parser. Run:
REBAR_DEV=cpu python verify_s94.py
"""

import json
import os
import subprocess
import sys

R = "/data/ornith-byte/runs"
REBAR = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(os.path.dirname(REBAR), "report.md")
sys.path.insert(0, REBAR)
os.environ.setdefault("REBAR_DEV", "cpu")

n = 0
fails = []


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def main():
    report = open(REP).read()
    i = report.index("### 94.")
    j = report.index("### 95.")
    check(i < j, "section 94 does not precede the gap list")
    sec = report[i:j]

    recs = [json.loads(l) for l in open(os.path.join(R, "xgloss_a.jsonl")) if l.strip()]
    finals = [r for r in recs if r["stage"] == "final"]
    check(len(finals) == 1, "expected exactly one final record")
    f = finals[0]
    acc = f["acc"]

    # the four conditions, full accuracy, as quoted
    for mode, want in (("honest", 0.4844), ("unseen", 0.2656),
                       ("swap", 0.375), ("absent", 0.0469)):
        check(abs(acc[mode]["full"] - want) < 5e-4,
              "%s full is %s, section quotes %s" % (mode, acc[mode]["full"], want))
        check(str(round(want, 3))[1:] in sec or "%.3f" % want in sec,
              "section does not quote %s full" % mode)

    # the frame is a ceiling in every condition
    for mode in ("honest", "unseen", "swap", "absent"):
        check(acc[mode]["skeleton"] == 1.0,
              "%s skeleton is %s, not the 1.000 the section claims"
              % (mode, acc[mode]["skeleton"]))

    # and it was already a ceiling at the first eval, which is the claim
    evals = [r for r in recs if r["stage"] == "eval"]
    check(len(evals) >= 1, "no eval records")
    first = evals[0]
    check(first["step"] == 1000, "first eval is at step %d" % first["step"])
    check(all(first["acc"][m]["skeleton"] == 1.0 for m in
              ("honest", "unseen", "swap", "absent")),
          "skeleton is not already 1.000 at the first eval")

    # slot equals full wherever the frame is perfect
    for mode in ("honest", "unseen", "swap"):
        check(acc[mode]["slot"] == acc[mode]["full"],
              "%s slot and full differ although the frame is perfect" % mode)
    check(acc["absent"]["slot"] > 0.45, "absent slot is not the quoted 0.516")

    check(f["answer_bytes"] == 1280049, "answer_bytes is %s" % f["answer_bytes"])
    check(abs(f["elapsed_s"] - 267.0) < 0.5, "elapsed_s is %s" % f["elapsed_s"])
    check(f["params"] == 8541952, "params is %s" % f["params"])
    init = [r for r in recs if r["stage"] == "init"]
    check(len(init) == 1 and init[0]["steps"] == 8000, "init steps is not 8,000")
    check(init[0]["batch"] == 16 and init[0]["seq"] == 128, "batch/seq changed")
    for mode in ("honest", "unseen", "swap", "absent"):
        check(init[0]["acc"][mode]["full"] == 0.0,
              "init %s is not zero, so the result is not from scratch" % mode)

    # the arithmetic the section does with those numbers
    floor = 1.0 / 6.0
    check(abs(floor - 0.166667) < 1e-6, "fixed-guess floor is not 1/6")
    check(abs(acc["honest"]["full"] / floor - 2.906) < 0.02,
          "honest/floor is %.3f, section says 2.9x" % (acc["honest"]["full"] / floor))
    check("2.9" in sec, "section does not quote the 2.9x")
    check("0.164" not in sec and "1/6 = 0.164" not in sec, "wrong floor quoted")

    # the modal-adjective floor: recomputed, then checked against the section
    import numpy as np
    import xgloss as G
    rng = np.random.default_rng(7)
    hit = 0
    draws = 600
    for _ in range(draws):
        _t, _ap, _al, m = G.episode(rng, "absent")
        w = m["words"]
        cnt = [w.count(k) for k in range(len(G.WORDS))]
        hit += int(G.WORDS[int(np.argmax(cnt))] == m["ent_word"])
    modal = hit / draws
    check(abs(modal - 0.42) < 0.05, "modal-adjective floor is %.3f, section says 0.42" % modal)
    check("0.42" in sec, "section does not quote the 0.42 modal floor")
    check("0.516" in sec, "section does not quote the absent slot")
    se = (0.42 * 0.58 / 64) ** 0.5
    check(abs((acc["absent"]["slot"] - 0.42) / se) < 2.0,
          "the excess over the modal floor is %.2f standard errors, not <2"
          % ((acc["absent"]["slot"] - 0.42) / se))

    # the corpus itself, by its own independent parser
    out = subprocess.run([sys.executable, os.path.join(REBAR, "xgloss_check.py"),
                          "--draw", "800"],
                         capture_output=True, text=True,
                         env=dict(os.environ, REBAR_DEV="cpu"))
    check(out.returncode == 0, "xgloss_check.py failed: %s" % out.stdout[-300:])
    check("OK " in out.stdout, "xgloss_check.py did not report OK")

    # the section's own claims about the corpus
    check("xgloss.py" in sec and "xgloss_check.py" in sec,
          "section does not name the corpus and its check")
    check("1,280,049" in sec, "section does not quote the supervised bytes")
    check("267.0" in sec, "section does not quote the elapsed time")
    check("8,541,952" in sec, "section does not quote the parameter count")
    check("  is  " in sec or '" is "' in sec, "section does not show the connective")

    if fails:
        print("FAIL %d of %d" % (len(fails), n))
        for m in fails[:15]:
            print("  -", m)
        return 1
    print("OK %d checks" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
