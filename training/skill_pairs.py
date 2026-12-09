#!/usr/bin/env python3
"""Compare two intent runs in pairs, not as two rates.

    python skill_pairs.py xctx/eval/aud300-base.json xctx/eval/aud300-s2400.json

Both arguments are report files. A pairing needs per-row `detail`, and the runlog
drops it while `eval_intent --out` keeps it, so a bare tag only resolves when the log
happens to carry detail - which it does not by default. The tag form stays as a
fallback for a report a future writer keeps whole; the file form is the normal call.

Two percentages over the same rows are not the same claim as a count of the rows that
moved, and the difference decides arguments. 20.3% against 13.0% at n=300 is a story
about a 7-point gap that invites "different sample"; the same data as pairs says how
many rows were right before and wrong after, how many went the other way, and whether
the disagreement is larger than the rows that never changed can explain.

The comparison is exact where it can be. A pair where both runs agree carries no
information about the difference, so it drops out, and what remains is a two-cell
table whose asymmetry is the whole finding (McNemar, chi-square with one degree of
freedom, no continuity correction because the counts here are neither tiny nor huge).

Rows are paired by their index in `detail`, which both runs build by walking the same
corpus in the same order. If the two runs did not score the same number of rows the
pairing is refused rather than truncated, because a truncated pairing would compare a
prefix against a prefix and call it a comparison.
"""
import argparse
import json
import os
import sys

DEFAULT_RUNLOG = "/data/ornith-byte/xctx/runs.jsonl"


def load(tag, runlog=DEFAULT_RUNLOG):
    """A report, from a file if that is what was named, else the last log row.

    `eval_intent --out` keeps the per-row detail and the runlog deliberately drops
    it, so a pairing has to be given the files; the tag path stays for any report
    that a future writer does keep whole.
    """
    if os.path.exists(tag):
        with open(tag) as handle:
            report = json.load(handle)
        report.setdefault("tag", os.path.basename(tag))
        if not report.get("detail"):
            raise SystemExit("%s carries no per-row detail" % tag)
        return report
    found = None
    with open(runlog) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("tag") == tag and row.get("detail"):
                found = row
    if found is None:
        raise SystemExit("no report with detail for tag %r in %s" % (tag, runlog))
    return found


def pair(before, after, field="exact"):
    """Counts for the four cells of a paired comparison.

    Returns the rows that only the first got, only the second got, both, and
    neither, plus the chi-square on the discordant two. Rows where the two runs
    agree cannot move the verdict, which is why a paired test can be decisive on
    the same data that a two-proportion test calls inconclusive.
    """
    left = before["detail"]
    right = after["detail"]
    if len(left) != len(right):
        raise SystemExit("%s scored %d rows and %s scored %d: a pairing needs the "
                         "same rows" % (before["tag"], len(left),
                                        after["tag"], len(right)))
    only_left = only_right = both = neither = 0
    for a, b in zip(left, right):
        la, lb = bool(a.get(field)), bool(b.get(field))
        if la and lb:
            both += 1
        elif la:
            only_left += 1
        elif lb:
            only_right += 1
        else:
            neither += 1
    split = only_left + only_right
    chi2 = (only_left - only_right) ** 2 / split if split else 0.0
    return {"field": field, "only_before": only_left, "only_after": only_right,
            "both": both, "neither": neither, "rows": len(left), "chi2": chi2}


def self_test():
    """The arithmetic, on a case whose answer is known by hand."""
    fails = []
    seen = []

    def gate(name, ok):
        seen.append(name)
        print("  %-58s %s" % (name, "ok" if ok else "FAIL"))
        if not ok:
            fails.append(name)

    # ten rows that only the first got, two that only the second got: the
    # discordant two-cells are 10 and 2, so chi2 = 64 / 12
    before = {"tag": "a", "detail": [{"exact": True}] * 10 + [{"exact": False}] * 2}
    after = {"tag": "b", "detail": [{"exact": False}] * 10 + [{"exact": True}] * 2}
    got = pair(before, after)
    gate("only-before counts the rows the first run alone got",
         got["only_before"] == 10)
    gate("only-after counts the rows the second run alone got",
         got["only_after"] == 2)
    gate("chi-square is (b - c)^2 / (b + c)", abs(got["chi2"] - 64.0 / 12) < 1e-9)

    # agreement carries no information: sixteen agree, so the split is zero
    # and the statistic is zero rather than a division by it
    same = {"tag": "c", "detail": [{"exact": True}] * 8 + [{"exact": False}] * 8}
    got = pair(same, {"tag": "d", "detail": list(same["detail"])})
    gate("a run against itself has no discordant rows", got["chi2"] == 0.0)
    gate("a run against itself is all agreement",
         got["both"] == 8 and got["neither"] == 8)

    # the four cells must add up to the rows, or a pairing has lost one
    got = pair(before, after)
    gate("the four cells account for every row",
         got["only_before"] + got["only_after"] + got["both"] + got["neither"]
         == got["rows"])

    # a shortened run is refused, not truncated
    try:
        pair(before, {"tag": "e", "detail": [{"exact": True}]})
        gate("a shorter run is refused rather than truncated", False)
    except SystemExit:
        gate("a shorter run is refused rather than truncated", True)

    print("%d gates, %d failed" % (len(seen), len(fails)))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--runlog", default=DEFAULT_RUNLOG)
    ap.add_argument("--field", default="exact")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    got = pair(load(a.before, a.runlog), load(a.after, a.runlog), a.field)
    print("%s: %d rows, %s before, %s after"
          % (got["field"], got["rows"], a.before, a.after))
    print("  only before  %3d" % got["only_before"])
    print("  only after   %3d" % got["only_after"])
    print("  both         %3d" % got["both"])
    print("  neither      %3d" % got["neither"])
    print("  discordant   %3d, chi-square %.2f on one degree of freedom"
          % (got["only_before"] + got["only_after"], got["chi2"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
