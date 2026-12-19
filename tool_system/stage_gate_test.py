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
    gate("bool counts are not counts",
         S.column(report(True, True), "unguessable") is None)
    gate("k greater than n is not a column",
         S.column(report(100, 150), "unguessable") is None)
    gate("a negative k is not a column",
         S.column(report(100, -5), "unguessable") is None)
    gate("integral JSON floats are accepted as counts",
         S.column({"summary": {"unguessable_n": 100.0,
                               "unguessable_exact_n": 30.0}},
                  "unguessable") == (30, 100))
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

    # The ruling itself: a record that disagrees with the exit code would let the
    # ladder's history claim a stage passed that the command refused.
    rec = S.ruling_record("t", "unguessable", {"ckpt": "/x/a.pt"},
                          {"ckpt": "/x/b.pt"}, (5, 177), (0, 177), 8, 1,
                          short_pct=9.0, short_floor_pct=7.0)
    gate("a ruling names both inputs, so it can be re-read later",
         rec["candidate"] == "/x/a.pt" and rec["reference"] == "/x/b.pt")
    gate("the intervals in the record are the printed intervals",
         rec["candidate_ci_pct"] == [round(100 * x, 1)
                                     for x in G.interval(5, 177)], rec)
    gate("the verdict is spelled out beside the exit code",
         rec["verdict"] == "fail" and rec["exit"] == 1, rec)
    gate("an unknown never records as a pass",
         S.ruling_record("t", "unguessable", {}, {}, None, None, None, 2,
                         short_pct=9.0, short_floor_pct=7.0)["verdict"]
         == "unknown")
    gate("a ruling is named after its checkpoint, or its report, or nothing",
         S.default_tag({"ckpt": "/x/w512.pt"}) == "gate-w512"
         and S.default_tag({}, "/data/r/s0.json") == "gate-s0"
         and S.default_tag(None, None) == "gate-unknown")
    gate("an unwritable ledger warns instead of changing a verdict",
         S.write_record("/nonexistent-dir/x.jsonl",
                        {"kind": "gate", "at": "2026-12-09T13:00:00-0300"}) is False)
    # The record used to be a bare dict, so this path could only test the write. Now
    # the record has to say what it is, and a caller that forgets has to hear about it
    # rather than write a row nothing can find.
    try:
        S.write_record("/nonexistent-dir/x.jsonl", {"a": 1})
        refused = ""
    except ValueError as why:
        refused = str(why)
    gate("a record that does not say what it is is refused, not written",
         "kind" in refused and "at" in refused)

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
        as_list = write("list.json", [1, 2, 3])
        ref = write("ref.json", reference)
        gate("the command exits 0 on a pass", call([good, ref, "9.0", "7.0"])[0] == 0)
        gate("the command exits 1 on a fail", call([bad, ref, "9.0", "7.0"])[0] == 1)
        gate("the command exits 2 when it cannot see its evidence",
             call([old, ref, "9.0", "7.0"])[0] == 2)
        gate("a JSON list report exits 2 instead of crashing",
             call([as_list, ref, "9.0", "7.0"])[0] == 2)

        code, records = call([good, ref, "9.6", "7.0"])
        gate("a pass writes exactly one ruling",
             code == 0 and len(records) == 1, records)
        one = records[0] if records else {}
        gate("the ruling says what it was",
             one.get("kind") == "gate" and one.get("verdict") == "pass"
             and one.get("exit") == 0, one)
        gate("the ruling carries the counts behind each clause",
             one.get("candidate_n") == 296 and one.get("candidate_k") == need
             and one.get("reference_n")
             == reference["summary"]["unguessable_n"]
             and one.get("reference_k")
             == reference["summary"]["unguessable_exact_n"], one)
        gate("and the bar it had to clear", one.get("need_k") == need, one)
        gate("and the short figures, so the floor stays recheckable",
             one.get("short_pct") == 9.6 and one.get("short_floor_pct") == 7.0, one)

        code, records = call([bad, ref, "9.0", "7.0"])
        gate("a fail records the fail it is",
             code == 1 and bool(records) and records[0]["verdict"] == "fail"
             and records[0]["exit"] == 1, records)

        code, records = call([old, ref, "9.0", "7.0"])
        gate("an unknown records unknown with nulls rather than zeros",
             code == 2 and bool(records) and records[0]["verdict"] == "unknown"
             and records[0]["candidate_k"] is None
             and records[0]["candidate_n"] is None, records)
        gate("and it is named after the report it tried to read",
             bool(records) and records[0]["tag"] == "gate-old", records)

        code, records = call([good, ref, "9.6", "7.0"],
                             runlog=os.path.join(tmp, "off.jsonl"))
        gate("an explicit path receives the ruling",
             code == 0 and len(records) == 1, records)
        code, records = call([good, ref, "9.6", "7.0"], runlog="")
        gate("an empty runlog rules without recording",
             code == 0 and records == [], records)

    print("GATE-%s: %d gate(s) failed" % ("OK" if not FAILS else "FAILED",
                                          len(FAILS)))
    return 1 if FAILS else 0


def call(args, runlog=None):
    """Run the command as a subprocess; return its exit code and what it recorded.

    The ledger is always pointed somewhere temporary: a suite that appended to the
    real run log would make every sweep look like a series of decisions nobody
    made, and the log's whole value is that its rows mean something.
    """
    import subprocess
    report_path, ref_path, short, floor = args
    owned = runlog is None
    if owned:
        handle, runlog = tempfile.mkstemp(suffix=".jsonl")
        os.close(handle)
        os.unlink(runlog)
    proc = subprocess.run(
        [sys.executable, os.path.join(TRAIN, "stage_gate.py"),
         "--report", report_path, "--reference", ref_path,
         "--short-pct", short, "--short-floor-pct", floor,
         "--runlog", runlog],
        capture_output=True, text=True)
    records = []
    if os.path.exists(runlog):
        with open(runlog, encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    if owned and os.path.exists(runlog):
        os.unlink(runlog)
    return proc.returncode, records


if __name__ == "__main__":
    sys.exit(main())
