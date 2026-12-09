#!/usr/bin/env python3
"""Gates for the cost probe, the instrument every memory wall in the plan rests on.

The probe had no suite at all until now. That meant the numbers that decided which recipes
were possible - 0.35 GB at 8,192, 5.28 GB at 32,768 in one call, 1.30 GB cut into 512-byte
pieces, 2.02 GB in the trainer's own step - were reproduced by hand and checked by nothing.
It imports torch, so it runs under the venv:

    run_suites.py -k cost_probe -p /data/ornith-byte/venv/bin/python

What is checked here is the part a peak cannot show. A peak is the price of a *shape*, and
a shape can be one the trainer refuses: `win_kv` truncates the carried keys
(`model/v6.py`, `wk[:, :, -wlim:]`), so the join below the window prices a shorter reach
rather than a cheaper window, and `train_intent.py` refuses that pair in one sentence -
"the carried keys are the only route by which a byte reaches past its own tile". Round
68's table read the 0.11 GB arm as an optimisation on exactly that confusion, so the probe
now writes the reach beside the peak and says whether the shape is one the trainer will
run. These gates hold that statement to the same rule the trainer enforces, because two
instruments disagreeing about what is legal is how a wall gets attributed to the wrong
term.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cost_probe as C  # noqa: E402

FAILS = []


def gate(name, ok, detail=""):
    print("%-4s %s" % ("ok" if ok else "FAIL", name))
    if not ok:
        if detail:
            print("     %s" % (detail,))
        FAILS.append(name)


def main():
    gate("a join that keeps the window is the window's reach, and legal",
         C.reach_of(32768, 32768) == (32768, True), C.reach_of(32768, 32768))
    gate("a join below the window is a shorter reach, and illegal",
         C.reach_of(32768, 1024) == (1024, False), C.reach_of(32768, 1024))
    gate("an unset join is the window rather than no keys",
         C.reach_of(8192, 0) == (8192, True), C.reach_of(8192, 0))
    # the flag must be the trainer's rule, not an approximation of it
    pairs = [(w, k) for w in (128, 512, 8192, 32768) for k in (0, 1, 128, 512,
                                                               8192, 32768, 40000)]
    gate("the flag is the trainer's rule over every pair",
         all((reach >= w) == legal for w, k in pairs
             for reach, legal in [C.reach_of(w, k)]))
    # and the warning has to survive in the flag's own help, since that is where a
    # caller reads what a win-kv row means before running one
    src = open(os.path.join(HERE, "cost_probe.py"), encoding="utf-8").read()
    help_text = re.search(r'"--win-kv".*?\n\s*ap\.add_argument', src, re.S)
    gate("the flag's help names the reach it truncates",
         bool(help_text) and "reach" in help_text.group(0)
         and "refuses" in help_text.group(0),
         help_text.group(0)[:200] if help_text else "no --win-kv argument found")

    print("\n%d gates, %d failed" % (5, len(FAILS)))
    print("COST-PROBE-OK" if not FAILS else "COST-PROBE-FAILED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
