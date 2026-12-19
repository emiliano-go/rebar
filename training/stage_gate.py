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
import math
import os
import sys
import time

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import ledger  # noqa: E402
from gate_stats import band, interval, smallest_k_clearing  # noqa: E402

RUNLOG = "/data/ornith-byte/xctx/runs.jsonl"


def column(report, name):
    """The (successes, trials) of a column, or None when the report lacks it.

    Counts rather than percentages: a report that rounds 37 of 296 to 12.5% cannot
    be asked later whether it cleared a threshold by one row, and the difference
    between clearing and missing is exactly one row at the sizes this ladder runs.
    """
    if not isinstance(report, dict):
        return None
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return None
    n = _count(summary.get("%s_n" % name))
    k = _count(summary.get("%s_exact_n" % name))
    if n is None or k is None or n <= 0 or k < 0 or k > n:
        return None
    return k, n


def _count(value):
    """An integral count, or None. Booleans are not counts."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            return None
        value = int(value)
    return value


def need_of(mine, theirs):
    """How many reads of the candidate's n would clear the reference, or None.

    One implementation, used both by the printed verdict and by the record, so a
    ruling cannot say one number in the terminal and another in the ledger.
    """
    if mine is None or theirs is None:
        return None
    ref_k, ref_n = theirs
    return smallest_k_clearing(interval(ref_k, ref_n)[1], mine[1])


def default_tag(cand, path=None):
    """A name for a ruling: the checkpoint it judged, or the report it tried to.

    The fallback matters for the unknown verdict, where the report may predate the
    columns and carry no checkpoint id: a row that cannot say which stage it was
    about is a row a later reader has to guess at, which is the thing this log
    exists to avoid.
    """
    named = ((cand or {}).get("ckpt") if isinstance(cand, dict) else None) \
        or path or "unknown"
    return "gate-" + os.path.basename(named).rsplit(".", 1)[0]


def ruling_record(tag, column_name, cand, ref, mine, theirs, need, code,
                  short_pct=None, short_floor_pct=None):
    """One ruling, as a row of the ladder's history.

    A verdict is a decision with a date, two inputs and a count behind every
    clause, and until now it existed in a plan table and a terminal's scrollback.
    The run log already carries every eval and every training step, so the gate
    writes here too and the ladder's past becomes queryable rather than
    reconstructed from a report. The unknown verdict is recorded rather than
    dropped: a ruling that could not be made is itself information, and it is the
    one case where a later reader must not assume the stage was judged.
    """
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tag": tag, "kind": "gate", "column": column_name,
        "candidate": (cand or {}).get("ckpt"),
        "reference": (ref or {}).get("ckpt"),
        "short_pct": short_pct, "short_floor_pct": short_floor_pct,
        "need_k": need,
        "verdict": "unknown" if code == 2 else ("pass" if code == 0 else "fail"),
        "exit": code,
    }
    for prefix, pair in (("candidate", mine), ("reference", theirs)):
        got = None if pair is None else interval(pair[0], pair[1])
        record[prefix + "_k"] = None if pair is None else pair[0]
        record[prefix + "_n"] = None if pair is None else pair[1]
        record[prefix + "_ci_pct"] = None if got is None else [
            round(100 * got[0], 1), round(100 * got[1], 1)]
    return record


def write_record(path, record):
    """Append one ruling. Returns True, or False with the reason on stderr.

    A gate must not report a stage as failed because its own log was unwritable,
    so a write failure is loud and does not change the exit code: the verdict is
    about the model, and the ledger is about the process.
    """
    if not path:
        return False
    try:
        ledger.append(record, path)
        return True
    except OSError as error:
        sys.stderr.write("stage gate: could not write the ruling (%s)\n" % error)
        return False


def rule(mine, theirs, short_pct=None, short_floor_pct=None):
    """The verdict as (passed, lines) so a caller can print it or test it.

    Separate from the printing because the rule is the thing worth gating: a
    command whose exit code is the ledger should be checkable without running an
    eval, and checkable on cases its authors did not have in front of them.
    """
    lines, passed = [], True
    if mine is None or theirs is None:
        return False, ["a report has no reading column with valid counts"]
    if (not isinstance(mine, tuple) or len(mine) != 2
            or not isinstance(theirs, tuple) or len(theirs) != 2
            or any(_count(v) is None for v in mine + theirs)
            or mine[1] <= 0 or theirs[1] <= 0
            or mine[0] < 0 or mine[0] > mine[1]
            or theirs[0] < 0 or theirs[0] > theirs[1]):
        return False, ["a report has no reading column with valid counts"]
    k, n = mine
    ref_k, ref_n = theirs
    my_band = interval(k, n)
    ref_band = interval(ref_k, ref_n)
    lines.append("reading, where a guess cannot answer: %d of %d = %.1f%%%s"
                 % (k, n, 100.0 * k / n, band(k, n)))
    lines.append("reference: %d of %d = %.1f%%%s"
                 % (ref_k, ref_n, 100.0 * ref_k / ref_n, band(ref_k, ref_n)))
    need = need_of(mine, theirs)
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
    ap.add_argument("--tag", default=None,
                    help="what to call this ruling in the run log; defaults to "
                         "gate-<candidate checkpoint name>")
    ap.add_argument("--runlog", default=RUNLOG,
                    help="where rulings are appended; an empty string turns the "
                         "record off, for a check that is not a decision")
    a = ap.parse_args()
    cand = ref = None
    try:
        with open(a.report, encoding="utf-8") as handle:
            cand = json.load(handle)
        with open(a.reference, encoding="utf-8") as handle:
            ref = json.load(handle)
    except (OSError, ValueError) as error:
        print("stage gate: cannot read the reports (%s)" % error)
        print("VERDICT: UNKNOWN - the gate could not see its evidence")
        write_record(a.runlog, ruling_record(
            a.tag or default_tag(cand, a.report), a.column, cand, ref, None,
            None, None, 2,
            a.short_pct, a.short_floor_pct))
        return 2
    tag = a.tag or default_tag(cand, a.report)
    if not isinstance(cand, dict) or not isinstance(ref, dict):
        print("stage gate: a report is not a JSON object")
        print("VERDICT: UNKNOWN - the gate could not see its evidence")
        write_record(a.runlog, ruling_record(
            tag, a.column, cand if isinstance(cand, dict) else {},
            ref if isinstance(ref, dict) else {}, None, None, None, 2,
            a.short_pct, a.short_floor_pct))
        return 2
    print("stage gate: %s" % (cand.get("ckpt") or a.report))
    print("       against: %s" % (ref.get("ckpt") or a.reference))
    try:
        mine = column(cand, a.column)
        theirs = column(ref, a.column)
        passed, lines = rule(mine, theirs, a.short_pct, a.short_floor_pct)
        need = need_of(mine, theirs)
    except Exception as error:  # a gate that crashed has not judged anything
        print("stage gate: internal error (%s)" % error)
        print("VERDICT: UNKNOWN - the gate could not see its evidence")
        write_record(a.runlog, ruling_record(
            tag, a.column, cand, ref, None, None, None, 2,
            a.short_pct, a.short_floor_pct))
        return 2
    if len(lines) == 1 and "no reading column" in lines[0]:
        for line in lines:
            print("  " + line)
        print("VERDICT: UNKNOWN - the gate could not see its evidence")
        write_record(a.runlog, ruling_record(
            tag, a.column, cand, ref, mine, theirs, need, 2,
            a.short_pct, a.short_floor_pct))
        return 2
    for line in lines:
        print("  " + line)
    print("VERDICT: %s" % ("PASS" if passed else "FAIL"))
    code = 0 if passed else 1
    where = write_record(a.runlog, ruling_record(
        tag, a.column, cand, ref, mine, theirs, need, code,
        a.short_pct, a.short_floor_pct))
    if where:
        print("  recorded as %s in %s" % (tag, a.runlog))
    return code


if __name__ == "__main__":
    sys.exit(main())
