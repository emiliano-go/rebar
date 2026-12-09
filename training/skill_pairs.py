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


def aligned(before, after):
    """Two reports row lists, or a refusal saying why they cannot be paired.

    Kept as one function rather than repeated in each test, because the day one caller
    forgets the digest check is the day a pairing quietly compares two corpora - which
    is a defect this file already had and a suite of gates exists to prevent.
    """
    left = before["detail"]
    right = after["detail"]
    if len(left) != len(right):
        raise SystemExit("%s scored %d rows and %s scored %d: a pairing needs the "
                         "same rows" % (before["tag"], len(left),
                                        after["tag"], len(right)))
    # The same number of rows is not the same rows, and the report carries the digest
    # that can tell them apart. Without this, two 300-row corpora pair silently and the
    # chi-square describes the difference between the corpora rather than the runs. A
    # side that has no digest is unknown rather than disagreeing, for the same reason
    # the geometry check reports unknown: a report written before the field existed
    # cannot testify either way.
    mine, theirs = before.get("rows_sha"), after.get("rows_sha")
    if mine and theirs and mine != theirs:
        raise SystemExit("%s scored rows %s and %s scored rows %s: a pairing needs "
                         "the same rows, not the same number of them"
                         % (before["tag"], theirs, after["tag"], mine))
    return left, right


def worth(before, after, field="answered", cost="exact"):
    """Of the rows that moved on a field, how many were right on another.

    The four cells of a pairing cannot tell a fall in willingness to speak from a fall
    in correctness: a row that began refusing and a row that began answering wrongly are
    the same discordant row. They are opposite claims about the product, though. For an
    assistant whose first duty is not to misinform, giving up a wrong answer is the duty
    working; giving up a right one is the cost. So this asks the question that decides
    it - of the rows that stopped answering, how many had been getting it right - and
    asks the mirror on the other side, counting a row that started answering as a gain
    only if it is right now.

    Measured on the S2e audit: 23 rows stopped answering at step 600 and 2 of them had
    been right (plan section 2.39), which is the difference between a run that is losing
    a skill and one that has learned to hold its tongue.
    """
    left, right = aligned(before, after)
    out = {"field": field, "cost": cost, "lost": 0, "lost_right": 0,
           "gained": 0, "gained_right": 0}
    for a, b in zip(left, right):
        if a.get(field) and not b.get(field):
            out["lost"] += 1
            if a.get(cost):
                out["lost_right"] += 1
        elif b.get(field) and not a.get(field):
            out["gained"] += 1
            if b.get(cost):
                out["gained_right"] += 1
    return out


def pair(before, after, field="exact"):
    """Counts for the four cells of a paired comparison.

    Returns the rows that only the first got, only the second got, both, and
    neither, plus the chi-square on the discordant two. Rows where the two runs
    agree cannot move the verdict, which is why a paired test can be decisive on
    the same data that a two-proportion test calls inconclusive.
    """
    left, right = aligned(before, after)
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

    # and the same number of rows is not the same rows
    one = {"tag": "f", "rows_sha": "aaaa", "detail": [{"exact": True}] * 2}
    two = {"tag": "g", "rows_sha": "bbbb", "detail": [{"exact": False}] * 2}
    try:
        pair(one, two)
        refused = ""
    except SystemExit as why:
        refused = str(why)
    gate("a same-length run on different rows is refused",
         "aaaa" in refused and "bbbb" in refused)
    gate("a same-length run on the same rows is paired",
         pair(one, dict(two, rows_sha="aaaa"))["only_before"] == 2)
    gate("a report without a digest is unknown, not refused",
         pair(one, {"tag": "h", "detail": [{"exact": False}] * 2})["only_before"] == 2)

    # A move on one field is not a move away from correctness, and the four cells count
    # a row that began refusing the same as one that began answering wrongly. Asked and
    # exact is the pair that separates them, so the arithmetic gets its own case.
    moves_from = {"tag": "i", "detail": [
        {"answered": True, "exact": True},      # stopped, and had been right
        {"answered": True, "exact": False},     # stopped, and had been wrong
        {"answered": True, "exact": False},     # stopped, and had been wrong
        {"answered": False, "exact": True},     # started, and is right now
        {"answered": False, "exact": False},    # started, and is wrong now
    ]}
    moves_to = {"tag": "j", "detail": [
        {"answered": False, "exact": False},
        {"answered": False, "exact": False},
        {"answered": False, "exact": False},
        {"answered": True, "exact": True},
        {"answered": True, "exact": False},
    ]}
    got = worth(moves_from, moves_to, "answered")
    gate("the rows that stopped are counted", got["lost"] == 3)
    gate("of those, only the ones that were right are counted",
         got["lost_right"] == 1)
    gate("the rows that started are judged by the second run's cost",
         got["gained"] == 2 and got["gained_right"] == 1)
    try:
        worth(moves_from, {"tag": "k", "detail": []}, "answered")
        gate("a shorter run is refused here too, not truncated", False)
    except SystemExit:
        gate("a shorter run is refused here too, not truncated", True)
    got = worth(moves_from, {"tag": "l", "detail": [dict(r) for r in moves_from["detail"]]},
                "answered")
    gate("a run against itself moves nothing",
         got["lost"] == 0 and got["gained"] == 0)

    print("%d gates, %d failed" % (len(seen), len(fails)))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("before", nargs="?")
    ap.add_argument("after", nargs="?")
    ap.add_argument("--runlog", default=DEFAULT_RUNLOG)
    ap.add_argument("--field", default="exact")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.before or not a.after:
        raise SystemExit("a pairing needs two reports; see --self-test for the "
                         "arithmetic. Both arguments are report files or tags, and a "
                         "tag only resolves when the runlog keeps per-row detail")
    before, after = load(a.before, a.runlog), load(a.after, a.runlog)
    got = pair(before, after, a.field)
    print("%s: %d rows, %s before, %s after"
          % (got["field"], got["rows"], a.before, a.after))
    print("  only before  %3d" % got["only_before"])
    print("  only after   %3d" % got["only_after"])
    print("  both         %3d" % got["both"])
    print("  neither      %3d" % got["neither"])
    print("  discordant   %3d, chi-square %.2f on one degree of freedom"
          % (got["only_before"] + got["only_after"], got["chi2"]))
    # A count of rows that moved cannot say whether the move was toward silence or
    # toward error, and those are opposite claims about the same number (section 2.39).
    # It only applies to a field other than exact, where asking the question would be
    # circular, so the line is conditional rather than always printed.
    if a.field != "exact":
        w = worth(before, after, a.field)
        print("  of the %d rows that stopped, %d were right before; of the %d that "
              "started, %d are right now" % (w["lost"], w["lost_right"],
                                             w["gained"], w["gained_right"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
