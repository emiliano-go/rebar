"""What the stage gate must decide, and what it must refuse to decide.

The gate's exit code is the ledger for a two-hour run, so its failure modes matter
more than its happy path. Three of them are the point of this suite: a candidate
that clears the reading bar but costs the short skill must fail, an unverified
short skill must not read as intact, and a report too old to carry counts must not
read as a pass - a gate that cannot see its evidence has found nothing, which is a
different answer from "found it good" and must not share a zero.

The statistics themselves are anchored to hand-computed Wilson values, because an
interval that is wrong in the permissive direction would clear stages that had not
earned it.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "training")
sys.path.insert(0, TRAIN)

import gate_stats as G  # noqa: E402
import stage_gate as S  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def near(got, want, tol=0.0005):
    return got is not None and abs(got - want) <= tol


def report(n, k, family="unguessable", short=None):
    """A report carrying only what the gate reads."""
    summary = {family + "_n": n, family + "_exact_n": k}
    if short is not None:
        summary["short_pct"] = short
    return {"ckpt": "synthetic-%d-of-%d" % (k, n), "summary": summary}


def main():
    print("stage gate: the rule, its boundaries, and the answers it must refuse")
    lo, hi = G.interval(3, 110)
    gate("3 of 110 is 0.9% to 7.7%, by hand", near(lo, 0.0093) and near(hi, 0.0771),
         (lo, hi))
    lo, hi = G.interval(0, 110)
    gate("an empty 110 is 0.0% to 3.4%", lo == 0.0 and near(hi, 0.0337), (lo, hi))
    lo, hi = G.interval(0, 400)
    gate("an empty 400 is 0.0% to 1.0%", lo == 0.0 and near(hi, 0.0095), (lo, hi))
    gate("more rows bound an empty column more tightly",
         G.interval(0, 400)[1] < G.interval(0, 110)[1])
    gate("an interval is symmetric about the same counts",
         near(G.interval(2, 110)[0], 1 - G.interval(108, 110)[1]))
    gate("every success reaches 1.0 and no success starts at 0.0",
         G.interval(110, 110)[1] == 1.0 and G.interval(0, 110)[0] == 0.0)
    gate("no rows means no interval rather than a zero-width one",
         G.interval(0, 0) is None and G.band(0, 0) == "")

    # The reference this ladder actually compares against: S2b's 3 of 110.
    ref_hi = G.interval(3, 110)[1]
    need = G.smallest_k_clearing(ref_hi, 296)
    gate("clearing S2b on 296 rows takes 32 reads, by hand", need == 32, need)
    gate("and one row fewer does not clear it",
         G.interval(need - 1, 296)[0] <= ref_hi < G.interval(need, 296)[0])
    gate("a harder reference never needs fewer rows",
         G.smallest_k_clearing(ref_hi / 2, 296)
         <= G.smallest_k_clearing(ref_hi, 296))

    reference = report(110, 3)
    passed, lines = S.rule(S.column(report(296, need), "unguessable"),
                           S.column(reference, "unguessable"),
                           short_pct=9.6, short_floor_pct=7.0)
    gate("a stage that clears the bar with the skill intact passes", passed, lines)
    passed, lines = S.rule(S.column(report(296, need - 1), "unguessable"),
                           S.column(reference, "unguessable"),
                           short_pct=9.6, short_floor_pct=7.0)
    gate("a stage one read short fails", not passed, lines)

    # The cycle target is a window that reads without costing the 82-byte skill,
    # so the two clauses are not independent evidence: passing one is not a pass.
    passed, lines = S.rule(S.column(report(296, need + 20), "unguessable"),
                           S.column(reference, "unguessable"),
                           short_pct=3.0, short_floor_pct=7.0)
    gate("reading that costs the short skill fails", not passed, lines)
    gate("and the reason names the short skill",
         any("short skill" in line for line in lines), lines)
    passed, lines = S.rule(S.column(report(296, need + 20), "unguessable"),
                           S.column(reference, "unguessable"))
    gate("an unmeasured short skill is not an intact one", not passed, lines)
    gate("and the report says so rather than staying silent",
         any("unverified" in line for line in lines), lines)

    # An old report, or one with no readable column, is an unknown answer.
    gate("a report without counts yields no column",
         S.column({"ckpt": "old", "rows": []}, "unguessable") is None)
    gate("a report whose column is empty yields no column",
         S.column(report(0, 0), "unguessable") is None)
    passed, lines = S.rule(None, S.column(reference, "unguessable"),
                           short_pct=9.0, short_floor_pct=7.0)
    gate("an unreadable column fails rather than passing", not passed, lines)

    # Counts, not percentages: 31 of 296 rounds to a passing 10.5%, and must not.
    summary = {"unguessable_n": 296, "unguessable_exact_n": 31,
               "unguessable_exact_pct": 10.5}
    gate("the gate reads counts and not the rounded percentage",
         S.column({"summary": summary}, "unguessable") == (31, 296))
    passed, _lines = S.rule(S.column({"summary": summary}, "unguessable"),
                            S.column(reference, "unguessable"),
                            short_pct=9.6, short_floor_pct=7.0)
    gate("so a percentage that rounds over the line still fails", not passed)

    passed, lines = S.rule(S.column(report(296, 5), "unguessable"),
                           S.column(report(296, 296), "unguessable"),
                           short_pct=9.6, short_floor_pct=7.0)
    gate("a reference nobody can clear is reported as unresolvable",
         not passed and any("unresolvable" in line for line in lines), lines)

    # The command itself, on files, including the exit code that must differ.
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, obj):
            path = os.path.join(tmp, name)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(obj, handle)
            return path

        good = write("good.json", report(296, need))
        bad = write("bad.json", report(296, need - 1))
        old = write("old.json", {"ckpt": "old", "rows": []})
        ref = write("ref.json", reference)
        gate("the command exits 0 on a pass",
             call([good, ref, "9.0", "7.0"]) == 0)
        gate("the command exits 1 on a fail",
             call([bad, ref, "9.0", "7.0"]) == 1)
        gate("the command exits 2 when it cannot see its evidence",
             call([old, ref, "9.0", "7.0"]) == 2)

    print("GATE-%s: %d gate(s) failed" % ("OK" if not FAILS else "FAILED",
                                          len(FAILS)))
    return 1 if FAILS else 0


def call(args):
    """Run the command as a subprocess and return only its exit code."""
    import subprocess
    report_path, ref_path, short, floor = args
    proc = subprocess.run(
        [sys.executable, os.path.join(TRAIN, "stage_gate.py"),
         "--report", report_path, "--reference", ref_path,
         "--short-pct", short, "--short-floor-pct", floor],
        capture_output=True, text=True)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
