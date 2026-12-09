"""Rule on a stage from the reports two runs already produced.

The ladder's decision has been prose for three rounds: the reading column's lower
bound must clear its predecessor's upper bound, over the families a guess cannot
answer, and the short skill must not fall. Every clause is a number in a report,
and a verdict assembled by hand at the end of a two-hour run is a verdict that can
be assembled wrongly - a filename guessed at, a percentage read off the wrong
column, two stages compared at different windows.

So the rule is one command. Exit 0 means every clause held, exit 1 means one did
not, and exit 2 means the inputs could not be read: a gate that cannot see its
evidence has not found the stage good, it has found nothing, and the two must not
share an exit code.
"""
import argparse
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gate_stats import band, interval, smallest_k_clearing  # noqa: E402


def column(report, name):
    """The (successes, trials) of a column, or None when the report lacks it.

    Counts rather than percentages: a report that rounds 37 of 296 to 12.5% cannot
    be asked later whether it cleared a threshold by one row, and the difference
    between clearing and missing is exactly one row at the sizes this ladder runs.
    """
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return None
    n = summary.get("%s_n" % name)
    k = summary.get("%s_exact_n" % name)
    if not isinstance(n, int) or not isinstance(k, int) or n <= 0:
        return None
    return k, n


def rule(mine, theirs, short_pct=None, short_floor_pct=None):
    """The verdict as (passed, lines) so a caller can print it or test it.

    Separate from the printing because the rule is the thing worth gating: a
    command whose exit code is the ledger should be checkable without running an
    eval, and checkable on cases its authors did not have in front of them.
    """
    lines, passed = [], True
    if mine is None or theirs is None:
        return False, ["a report has no reading column with counts"]
    k, n = mine
    ref_k, ref_n = theirs
    my_band = interval(k, n)
    ref_band = interval(ref_k, ref_n)
    lines.append("reading, where a guess cannot answer: %d of %d = %.1f%%%s"
                 % (k, n, 100.0 * k / n, band(k, n)))
    lines.append("reference: %d of %d = %.1f%%%s"
                 % (ref_k, ref_n, 100.0 * ref_k / ref_n, band(ref_k, ref_n)))
    need = smallest_k_clearing(ref_band[1], n)
    if need is None:
        lines.append("no count of %d clears %.1f%%, so this comparison is "
                     "unresolvable at this size" % (n, 100 * ref_band[1]))
        passed = False
    else:
        lines.append("clears it only from %d of %d (%.1f%%): %s"
                     % (need, n, 100.0 * need / n,
                        "yes" if k >= need else "no, it has %d" % k))
        if my_band[0] <= ref_band[1]:
            passed = False
    if short_pct is not None and short_floor_pct is not None:
        ok = short_pct >= short_floor_pct
        lines.append("short skill %.1f%% against a floor of %.1f%%: %s"
                     % (short_pct, short_floor_pct, "ok" if ok else "below"))
        if not ok:
            passed = False
    else:
        lines.append("short skill not given, so retention is unverified")
        passed = False
    return passed, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", required=True,
                    help="the candidate stage's eval_window report")
    ap.add_argument("--reference", required=True,
                    help="the report of the stage it must beat")
    ap.add_argument("--column", default="unguessable",
                    choices=("unguessable", "visible"),
                    help="which reading column to judge; the guessable families "
                         "are excluded from the first, which is the gate")
    ap.add_argument("--short-pct", dest="short_pct", type=float, default=None,
                    help="the candidate's short-skill exact percentage")
    ap.add_argument("--short-floor-pct", dest="short_floor_pct", type=float,
                    default=None,
                    help="the lowest short skill that still counts as intact")
    a = ap.parse_args()
    try:
        with open(a.report, encoding="utf-8") as handle:
            cand = json.load(handle)
        with open(a.reference, encoding="utf-8") as handle:
            ref = json.load(handle)
    except (OSError, ValueError) as error:
        print("stage gate: cannot read the reports (%s)" % error)
        print("VERDICT: UNKNOWN - the gate could not see its evidence")
        return 2
    print("stage gate: %s" % (cand.get("ckpt") or a.report))
    print("       against: %s" % (ref.get("ckpt") or a.reference))
    passed, lines = rule(column(cand, a.column), column(ref, a.column),
                         a.short_pct, a.short_floor_pct)
    if len(lines) == 1 and "no reading column" in lines[0]:
        for line in lines:
            print("  " + line)
        print("VERDICT: UNKNOWN - the gate could not see its evidence")
        return 2
    for line in lines:
        print("  " + line)
    print("VERDICT: %s" % ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
