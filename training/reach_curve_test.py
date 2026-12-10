#!/usr/bin/env python3
"""The sweep's door to the reach curve's gates.

reach_curve keeps its gates beside the code they guard, behind --self-test. This is the
other half of the arrangement, for the same reason it exists for the skill curve: the
standing sweep runs them, so a refusal that regresses is caught by the suite rather than
by whoever remembers to type a flag.

What they protect is narrow and load-bearing, and every one of them is a way to score a
model that is not the one that ran. A checkpoint carrying a summarised carry, scored by
the ring decoder, answers from a different past. The same checkpoint scored without
--summary-tiles drops its compressor, because load_model is strict=False and a dropped
weight is a log line rather than an error. And a report drawn beside the others at another
window or bank describes a different claim entirely. None of those throws; all three print
a number.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import reach_curve
from reach_curve import *  # noqa: F401,F403


def self_test():
    fails, seen = [], []

    def gate(name, ok, detail=None):
        seen.append(name)
        print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
        if not ok:
            fails.append(name)
            if detail is not None:
                print("       " + repr(detail)[:300])

    room = tempfile.mkdtemp()
    for n in (600, 1200, 4800):
        open(os.path.join(room, "run-step%d.pt" % n), "w").close()
    found = discover(os.path.join(room, "run.pt"))
    gate("checkpoints are ordered by the number they carry, not as text",
         [s for s, _ in found] == [600, 1200, 4800], found)

    pair = os.path.join(room, "prof")
    os.makedirs(os.path.join(pair, "reach-train"))
    os.makedirs(os.path.join(pair, "reach"))
    open(os.path.join(pair, "reach", "val.jsonl"), "w").close()
    got, why_pool = val_for({"long": os.path.join(pair, "reach-train")}, "")
    gate("a run is judged on the held-out sibling of the pool it trained on",
         got == os.path.join(pair, "reach", "val.jsonl") and why_pool == "",
         (got, why_pool))
    gate("and that is a row file inside the sibling, never the profile directory",
         got != os.path.join(pair, "reach") and "reach-train" not in got, got)
    # These two gates used to assert that the sibling directory itself was returned, which
    # is the defect: eval_window took it as --val and died on it. The intent underneath
    # them was right and is what is still gated - the rows are the sibling's, and never
    # the pool's - so the assertion moved to the row file and the directory case got a
    # gate of its own, because that is the shape the corpus actually has.
    loose = os.path.join(room, "loose.jsonl")
    open(loose, "w").close()
    # The heartbeat has to bracket a point, not follow it. A sweep whose only line comes
    # after the work is indistinguishable from a wedged one for the whole duration of the
    # first point, which is what happened at 16,384: the log held one decoder note for
    # twenty-seven minutes while the job was in fact at 99.5 percent of a core.
    import io
    from contextlib import redirect_stdout
    point_dir = tempfile.mkdtemp()
    point = os.path.join(point_dir, "run-step10.pt")
    open(point, "w").close()
    real_cmd = eval_cmd
    reach_curve.eval_cmd = lambda *a, **k: [sys.executable, "-c", "pass"]
    spoken = io.StringIO()
    try:
        with redirect_stdout(spoken):
            report, failed = score(point, {"window": 8, "carry": 8, "val": "x"},
                                   0, point_dir, True)
    finally:
        reach_curve.eval_cmd = real_cmd
    said = spoken.getvalue()
    gate("a point says it is starting before it starts",
         "scoring run-step10.json" in said, said)
    gate("and says how long it cost when it ends",
         "scored run-step10.json in" in said, said)
    gate("a failed point still says how long it spent failing",
         "failed after" in said or failed == "", (said, failed))

    gate("a pool given as a row file is used as it stands",
         val_for({"long": loose}, "") == (loose, ""))
    loose_dir = os.path.join(room, "loosedir")
    os.makedirs(loose_dir)
    refused, why_dir = val_for({"long": loose_dir}, "")
    gate("and one given as a directory with no rows refuses rather than passing it on",
         refused == "" and "no val.jsonl" in why_dir, (refused, why_dir))
    os.makedirs(os.path.join(room, "solo-train"))
    got3, why3 = val_for({"long": os.path.join(room, "solo-train")}, "")
    gate("a training pool with no sibling is refused, naming the one it trained on",
         got3 == "" and "sibling" in why3 and "solo-train" in why3, (got3, why3))
    gate("an explicit --val is never second-guessed",
         val_for({"long": "/x/reach-train"}, "/y/mine")[0] == "/y/mine")

    decode, why = decode_for({"summary_tiles": 1536})
    gate("a summarised carry is scored by re-prefilling, not by the ring",
         decode == "repfill" and "1536" in why, (decode, why))
    gate("and a run without summaries keeps the shipped decoder",
         decode_for({"summary_tiles": 0})[0] == "stepper")
    solo = os.path.join(room, "solo.pt")
    open(solo, "w").close()
    gate("a run with no cadence and one file is one point, not none",
         discover(solo, 3000) == [(3000, solo)], discover(solo, 3000))
    gate("and its step stays zero rather than being invented",
         discover(solo) == [(0, solo)], discover(solo))
    pair = os.path.join(room, "pair.pt")
    open(pair, "w").close()
    open(os.path.join(room, "pair-step100.pt"), "w").close()
    got = discover(pair, 200)
    gate("a run with both cadence files and a final file ends on the final one",
         [s for s, _ in got] == [100, 200], got)
    gate("and no checkpoint is listed twice", len({p for _, p in got}) == len(got))

    gate("an empty curve says which checkpoint it is waiting for",
         "missing.pt" in empty_curve_note({"out": os.path.join(room, "missing.pt")}),
         empty_curve_note({"out": os.path.join(room, "missing.pt")}))
    gate("and a curve with a point says nothing extra",
         empty_curve_note({"out": solo, "steps": 3000}) == "")

    gate("a run with no record is not assumed to carry summaries",
         decode_for({})[0] == "stepper")
    gate("and a copy-biased run is scored by repfill, never the stepper",
         decode_for({"copy_ngram": 4})[0] == "repfill")

    geom = {"val": "/x/val.jsonl", "window": 16384, "carry": 4096,
            "summary_tiles": 1536, "summary_rate": 8, "decode": "repfill",
            "tile": 512, "out": "/x/run.pt"}
    cmd = eval_cmd("/x/c.pt", geom, 160, "t", "/x/r.json")
    gate("the eval asks for the window the run claims",
         cmd[cmd.index("--window") + 1] == "16384", cmd)
    gate("and the bank it was trained on",
         cmd[cmd.index("--carry") + 1] == "4096")
    gate("and the decoder the record says can read it",
         cmd[cmd.index("--decode") + 1] == "repfill")
    gate("and the summarised carry, or the compressor would be dropped",
         cmd[cmd.index("--summary-tiles") + 1] == "1536"
         and cmd[cmd.index("--summary-rate") + 1] == "8")
    gate("and the forward unit it was trained in, or the join moves",
         cmd[cmd.index("--tile") + 1] == "512", cmd)
    gate("and the copy bias, or the head would be scored switched off",
         eval_cmd("/x/c.pt", dict(geom, copy_ngram=4), 160, "t", "/x/r.json")[
             eval_cmd("/x/c.pt", dict(geom, copy_ngram=4), 160, "t", "/x/r.json").index("--copy-ngram") + 1] == "4"
         and "--copy-ngram" not in cmd)
    gate("a run that recorded no tile asks for none rather than for zero",
         "--tile" not in eval_cmd("/x/c.pt", dict(geom, tile=0), 160, "t",
                                 "/x/r.json"))
    gate("a summarised run with no rate is refused, not given a kernel",
         "kernel is the rate" in (rate_for(dict(geom, summary_rate=None))[1] or ""),
         rate_for(dict(geom, summary_rate=None)))
    gate("and a run without summaries needs no rate at all",
         rate_for({"summary_tiles": 0}) == (None, ""))

    def rep(**kw):
        base = {"summary": {"window": 16384, "carry": 4096, "val": "/x/val.jsonl",
                            "around_answer": True,
                            "sliced_n": 3, "visible_n": 2, "visible_exact_n": 1,
                            "out_of_view_n": 1, "out_of_view_exact_n": 0}}
        base["summary"].update(kw)
        return base

    gate("a report at the run geometry is read as columns",
         columns(rep(), geom)[1] == "")
    gate("the eval asks for the around-answer instrument, not whole documents",
         "--around-answer" in cmd, cmd)
    ok, why = columns(rep(around_answer=False), geom)
    gate("a report from the whole-document path is refused, naming the flag",
         ok is None and "around-answer" in why, why)
    ok, why = columns(rep(val="/y/other/val.jsonl"), geom)
    gate("a base scored on another pool is refused, naming both pools",
         ok is None and "other" in why and "x" in why, why)

    import contextlib
    import io

    def shown(rows):
        box = io.StringIO()
        with contextlib.redirect_stdout(box):
            render(rows, geom)
        return box.getvalue()

    short = {"label": "base", "report": "r",
             "summary": {"window": 16384, "carry": 4096, "val": "/x/val.jsonl",
                         "around_answer": True, "reach": 4096, "legal": False,
                         "sliced_n": 104, "visible_n": 104, "visible_exact_n": 0,
                         "out_of_view_n": 0, "out_of_view_exact_n": 0}}
    gate("a report that does not state its compressor cannot be the run's own row",
         "none" in compressor_mismatch({}, geom)
         and "1536" in compressor_mismatch({}, geom), compressor_mismatch({}, geom))
    gate("and a report that states the right one is read as the run's own",
         compressor_mismatch({"summary_tiles": 1536}, geom) == "")
    gate("a run with no summarised carry asks nothing of the report",
         compressor_mismatch({}, {"window": 8192, "carry": 8192, "summary_tiles": 0}) == "")
    gate("and one that states a different count is refused, naming both",
         "64" in compressor_mismatch({"summary_tiles": 64}, geom)
         and "1536" in compressor_mismatch({"summary_tiles": 64}, geom))

    def rr(want, visible, exact):
        return {"want": want, "visible": visible, "exact": exact}

    pair_a = [rr("a", None, True), rr("b", None, False),
              rr("c", True, True), rr("d", False, True)]
    pair_b = [rr("a", None, False), rr("b", None, True),
              rr("c", True, False), rr("d", False, True)]
    twin, twin_why = paired_twin(pair_a, pair_b)
    gate("the twin pairs only the rows that were out of view in both reports",
         twin is not None and twin["n"] == 3 and not twin_why, twin)
    gate("and counts one gain and one loss rather than a net of zero",
         twin["gained"] == 1 and twin["lost"] == 1 and twin["p"] == 1.0, twin)
    gate("a report over a different number of rows is refused, not differenced",
         "4 and 5" in paired_twin(pair_a, pair_b + [rr("e", None, True)])[1],
         paired_twin(pair_a, pair_b + [rr("e", None, True)])[1])
    swapped = [rr("zzz" if not i else w, v, e)
               for i, (w, v, e) in enumerate(pair_b)]
    gate("and one that asks a different question at row 1 is refused by row",
         "row 1 asks" in paired_twin(pair_a, swapped)[1],
         paired_twin(pair_a, swapped)[1])
    gate("twenty-five lost to none gained reproduces the p the plan recorded by hand",
         mc_nemar(25, 0) < 0.001 and mc_nemar(3, 0) > 0.2,
         (mc_nemar(25, 0), mc_nemar(3, 0)))

    class _Done:
        def __init__(self, code, err="", out=""):
            self.returncode, self.stderr, self.stdout = code, err, out

    oom = "RuntimeError: CUDA out of memory" + chr(10) + "Tried to allocate 2.00 GiB"
    gate("a point that fails says why it is empty, with its exit code",
         "exit 2" in failed_tail(_Done(2, oom))
         and "CUDA out of memory" in failed_tail(_Done(2, oom)),
         failed_tail(_Done(2, "boom")))
    gate("and a failure with no output still says something rather than nothing",
         "no output" in failed_tail(_Done(9)), failed_tail(_Done(9)))
    three = "first" + chr(10) + "second" + chr(10) + "last"
    gate("the tail is the end of the output, not its beginning",
         "last" in failed_tail(_Done(1, three))
         and "first" not in failed_tail(_Done(1, three)),
         failed_tail(_Done(1, three)))

    absent = curve(geom, "/x/nope.json", 160, room, False)
    gate("a base report that does not exist is a row saying so, not an absent control",
         any(r["label"] == "base" and "nope.json" in (r.get("note") or "") for r in absent),
         [r["label"] for r in absent])
    gate("and the table prints that sentence rather than a bare no report",
         "nope.json" in shown(absent))

    text = shown([short])
    gate("a base that reaches less than the run says so in its own row",
         "reaches 4096" in text, text.strip().splitlines()[-1][:80])
    gate("and a shorter-reach control is not called an illegal geometry",
         "not a legal geometry" not in text, text.strip().splitlines()[-1][:80])
    illegal = {"label": "3000", "report": "r",
               "summary": dict(short["summary"], reach=16384, legal=False)}
    gate("while a row of the run's own that is illegal does say so",
         "not a legal geometry" in shown([illegal]),
         shown([illegal]).strip().splitlines()[-1][:80])
    whole = {"label": "3000", "report": "r",
             "summary": dict(short["summary"], reach=16384, legal=True)}
    gate("and a row that reaches the whole window adds nothing to its note",
         "reaches" not in shown([whole]))

    twinned = dict(whole, twin={"n": 56, "gained": 0, "lost": 25, "p": 0.0001})
    text = shown([twinned])
    gate("a paired row prints its discordant counts and its p, not a percentage",
         "out of view 0 gained / 25 lost of 56" in text and "p=0.00" in text,
         text.strip().splitlines()[-1][:90])
    gate("and an unpaired row says why rather than showing nothing",
         "not paired: no base report" in shown([dict(whole, twin_why="no base report")]))

    try:
        eval_cmd("/x/c.pt", dict(geom, sink=1), 160, "t", "/x/r.json")
        refused_sink = ""
    except SystemExit as why_sink:
        refused_sink = str(why_sink)
    gate("a run carrying sink tiles is refused, naming how many",
         "sink tile" in refused_sink and "1" in refused_sink, refused_sink[:80])

    ok, why = columns(rep(window=8192), geom)
    gate("a report written at another window is refused, naming both",
         ok is None and "8192" in why and "16384" in why, why)
    ok, why = columns(rep(carry=16384), geom)
    gate("a report written on another bank is refused",
         ok is None and "16384" in why, why)
    ok, why = columns({"summary": {"window": 16384, "carry": 4096}}, geom)
    gate("a report carrying no columns is a gap rather than zeroes",
         ok is None and "columns" in why, why)
    # A predecessor on another bank is the comparison this column exists to make, and
    # asking the report about itself would never have caught it.
    ok, why = columns(rep(carry=16384), geom)
    gate("a predecessor measured on another bank is refused, not drawn as base",
         ok is None and "16384" in why and "4096" in why, why)
    gate("and the union prints the two failures it is made of",
         "1 cut" in away_cell({"out_of_view_n": 3, "out_of_view_exact_n": 1,
                                "out_of_view_truncated_n": 1,
                                "out_of_view_absent_n": 2}),
         away_cell({"out_of_view_n": 3, "out_of_view_exact_n": 1,
                    "out_of_view_truncated_n": 1, "out_of_view_absent_n": 2}))
    gate("an unrecorded column reads as unknown, not as nothing measured",
         cell(None, None).strip() == "unknown" and cell(0, 0).strip() == "no rows",
         (cell(None, None), cell(0, 0)))
    gate("an unscored checkpoint is a gap, not an invented row",
         score(os.path.join(room, "run-step600.pt"), geom, 0, room,
               run=False)[0] is None)

    # A cadenced run stopping on a boundary writes the step file and the final file at the
    # same step. Two rows under one label is not a two-point curve.
    dup = os.path.join(room, "dup.pt")
    open(dup, "w").close()
    open(os.path.join(room, "dup-step600.pt"), "w").close()
    one = discover(dup, 600)
    gate("a run that stops on a cadence boundary is one point, not two",
         len(one) == 1 and one[0][0] == 600, one)
    gate("and the row scored is the file the record names, not its step sibling",
         one and os.path.basename(one[0][1]) == "dup.pt", one)
    two = os.path.join(room, "two.pt")
    open(two, "w").close()
    open(os.path.join(room, "two-step600.pt"), "w").close()
    both = discover(two, 900)
    gate("a real curve keeps every step and still ends on the record step",
         [s for s, _ in both] == [600, 900], both)

    # A profile is a directory, and the directory is not a row file.
    prof = os.path.join(room, "prof")
    os.makedirs(prof, exist_ok=True)
    open(os.path.join(prof, "val.jsonl"), "w").close()
    open(os.path.join(prof, "train.jsonl"), "w").close()
    gate("a profile directory resolves to the rows inside it",
         judged_rows(prof)[0] == os.path.join(prof, "val.jsonl"), judged_rows(prof))
    gate("a sibling pool resolves through its profile to the held-out rows",
         val_for({"long": prof + "-train"}, "")[0] == os.path.join(prof, "val.jsonl"),
         val_for({"long": prof + "-train"}, ""))
    empty = os.path.join(room, "emptyprof")
    os.makedirs(empty, exist_ok=True)
    gate("a profile with no rows refuses and names it rather than passing a directory",
         judged_rows(empty)[0] == "" and "no val.jsonl" in judged_rows(empty)[1],
         judged_rows(empty))
    gate("a row file is passed through untouched",
         judged_rows(os.path.join(prof, "val.jsonl"))[0]
         == os.path.join(prof, "val.jsonl"))
    gate("and a path that is neither says so",
         judged_rows(os.path.join(room, "gone.jsonl"))[0] == "")

    # A scored eval is one row. Two tools writing one produces a log that counts evals
    # twice and a curve with two points at the same step.
    cmd = eval_cmd("/ck/x-step500.pt",
                   {"val": "/data/v/val.jsonl", "window": 16384, "carry": 4096,
                    "decode": "repfill", "tile": 512, "summary_tiles": 1536,
                    "summary_rate": 8},
                   5, "x-step500", "/tmp/r.json")
    gate("the curve tells its eval not to write the row the curve will write",
         "--runlog" in cmd and cmd[cmd.index("--runlog") + 1] == "", cmd)
    gate("and it still asks for the placement path, without which nothing is sliced",
         "--around-answer" in cmd, cmd)
    gate("and still carries the tile and the rate it read from the record",
         cmd[cmd.index("--tile") + 1] == "512"
         and cmd[cmd.index("--summary-rate") + 1] == "8", cmd)

    # A point measured into another directory is still this run's measurement, and a
    # point measured nowhere is a gap rather than an eval nobody asked for.
    here = os.path.join(room, "reports-here")
    there = os.path.join(room, "reports-there")
    os.makedirs(here)
    os.makedirs(there)
    open(os.path.join(there, "run-step600.json"), "w").close()
    got_report, why_point = score(os.path.join(room, "run-step600.pt"), {}, 0,
                                  [here, there], False)
    gate("a report already written for this checkpoint elsewhere is reused, not remade",
         got_report == os.path.join(there, "run-step600.json") and why_point == "",
         (got_report, why_point))
    got_report, why_point = score(os.path.join(room, "run-step1200.pt"), {}, 0,
                                  [here, there], False)
    gate("and a point existing nowhere is a gap, never an eval nobody asked for",
         got_report is None and why_point == "", (got_report, why_point))
    got_report, why_point = score(os.path.join(room, "run-step1200.pt"), {}, 0, here, False)
    gate("a bare directory is still accepted, as every earlier caller passed one",
         got_report is None and why_point == "", (got_report, why_point))

    # The one path nothing called: a curve reaching its scorer. The rename from a single
    # out dir to a search path went through every caller the self-test exercised and left
    # this loop naming a variable that no longer existed, which is a NameError on the first
    # real run and not one line of it inside a gate.
    blank = {"out": os.path.join(room, "run.pt"), "val": [], "window": 128,
             "carry": 128, "decode": "window", "tile": 0, "sink": 0,
             "summary_tiles": 0, "summary_rate": None}
    curve_rows = curve(blank, "", 0, [here], False)
    gate("a curve over unscored checkpoints is gaps, and it reaches its scorer",
         len(curve_rows) == 3 and all(r.get("label") for r in curve_rows), curve_rows)

    print("\nREACH-OK: %d gate(s), %d failed" % (len(seen), len(fails)))
    return 1 if fails else 0


def main():
    return self_test()


if __name__ == "__main__":
    sys.exit(main())

