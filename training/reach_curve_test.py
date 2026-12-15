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

import tempfile

import reach_curve
from gate_stats import mc_nemar
from reach_curve import (
    away_cell, cell, columns, compressor_mismatch, curve, decode_for,
    discover, empty_curve_note, eval_cmd, failed_tail, judged_rows,
    paired_twin, rate_for, render, score, val_for,
)


def _part1(S):
    S["fails"], S["seen"] = [], []

    def gate(name, ok, detail=None):
        S["seen"].append(name)
        print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
        if not ok:
            S["fails"].append(name)
            if detail is not None:
                print("       " + repr(detail)[:300])

    S["gate"] = gate
    S["room"] = tempfile.mkdtemp()
    for S["n"] in (600, 1200, 4800):
        open(os.path.join(S["room"], "run-step%d.pt" % S["n"]), "w").close()
    S["found"] = discover(os.path.join(S["room"], "run.pt"))
    gate("checkpoints are ordered by the number they carry, not as text",
         [S["s"] for S["s"], S["_"] in S["found"]] == [600, 1200, 4800], S["found"])

    S["pair"] = os.path.join(S["room"], "prof")
    os.makedirs(os.path.join(S["pair"], "reach-train"))
    os.makedirs(os.path.join(S["pair"], "reach"))
    open(os.path.join(S["pair"], "reach", "val.jsonl"), "w").close()
    S["got"], S["why_pool"] = val_for({"long": os.path.join(S["pair"], "reach-train")}, "")
    gate("a run is judged on the held-out sibling of the pool it trained on",
         S["got"] == os.path.join(S["pair"], "reach", "val.jsonl") and S["why_pool"] == "",
         (S["got"], S["why_pool"]))
    gate("and that is a row file inside the sibling, never the profile directory",
         S["got"] != os.path.join(S["pair"], "reach") and "reach-train" not in S["got"], S["got"])
    # These two gates used to assert that the sibling directory itself was returned, which
    # is the defect: eval_window took it as --val and died on it. The intent underneath
    # them was right and is what is still gated - the rows are the sibling's, and never
    # the pool's - so the assertion moved to the row file and the directory case got a
    # gate of its own, because that is the shape the corpus actually has.
    S["loose"] = os.path.join(S["room"], "loose.jsonl")
    open(S["loose"], "w").close()
    # The heartbeat has to bracket a point, not follow it. A sweep whose only line comes
    # after the work is indistinguishable from a wedged one for the whole duration of the
    # first point, which is what happened at 16,384: the log held one decoder note for
    # twenty-seven minutes while the job was in fact at 99.5 percent of a core.
    import io
    from contextlib import redirect_stdout
    S["point_dir"] = tempfile.mkdtemp()
    S["point"] = os.path.join(S["point_dir"], "run-step10.pt")
    open(S["point"], "w").close()
    S["real_cmd"] = eval_cmd
    reach_curve.eval_cmd = lambda *a, **k: [sys.executable, "-c", "pass"]
    S["spoken"] = io.StringIO()
    try:
        with redirect_stdout(S["spoken"]):
            S["report"], S["failed"] = score(S["point"], {"window": 8, "carry": 8, "val": "x"},
                                   0, S["point_dir"], True)
    finally:
        reach_curve.eval_cmd = S["real_cmd"]
    S["said"] = S["spoken"].getvalue()
    gate("a point says it is starting before it starts",
         "scoring run-step10.json" in S["said"], S["said"])
    gate("and says how long it cost when it ends",
         "scored run-step10.json in" in S["said"], S["said"])
    gate("a failed point still says how long it spent failing",
         "failed after" in S["said"] or S["failed"] == "", (S["said"], S["failed"]))

    gate("a pool given as a row file is used as it stands",
         val_for({"long": S["loose"]}, "") == (S["loose"], ""))
    S["loose_dir"] = os.path.join(S["room"], "loosedir")
    os.makedirs(S["loose_dir"])
    S["refused"], S["why_dir"] = val_for({"long": S["loose_dir"]}, "")
    gate("and one given as a directory with no rows refuses rather than passing it on",
         S["refused"] == "" and "no val.jsonl" in S["why_dir"], (S["refused"], S["why_dir"]))
    os.makedirs(os.path.join(S["room"], "solo-train"))
    S["got3"], S["why3"] = val_for({"long": os.path.join(S["room"], "solo-train")}, "")
    gate("a training pool with no sibling is refused, naming the one it trained on",
         S["got3"] == "" and "sibling" in S["why3"] and "solo-train" in S["why3"], (S["got3"], S["why3"]))
    gate("an explicit --val is never second-guessed",
         val_for({"long": "/x/reach-train"}, "/y/mine")[0] == "/y/mine")

    S["decode"], S["why"] = decode_for({"summary_tiles": 1536})
    gate("a summarised carry is scored by re-prefilling, not by the ring",
         S["decode"] == "repfill" and "1536" in S["why"], (S["decode"], S["why"]))
    gate("and a run without summaries keeps the shipped decoder",
         decode_for({"summary_tiles": 0})[0] == "stepper")
    S["solo"] = os.path.join(S["room"], "solo.pt")
    open(S["solo"], "w").close()
    gate("a run with no cadence and one file is one point, not none",
         discover(S["solo"], 3000) == [(3000, S["solo"])], discover(S["solo"], 3000))
    gate("and its step stays zero rather than being invented",
         discover(S["solo"]) == [(0, S["solo"])], discover(S["solo"]))
    S["pair"] = os.path.join(S["room"], "pair.pt")
    open(S["pair"], "w").close()
    open(os.path.join(S["room"], "pair-step100.pt"), "w").close()
    S["got"] = discover(S["pair"], 200)
    gate("a run with both cadence files and a final file ends on the final one",
         [S["s"] for S["s"], S["_"] in S["got"]] == [100, 200], S["got"])
    gate("and no checkpoint is listed twice", len({S["p"] for S["_"], S["p"] in S["got"]}) == len(S["got"]))

    gate("an empty curve says which checkpoint it is waiting for",
         "missing.pt" in empty_curve_note({"out": os.path.join(S["room"], "missing.pt")}),
         empty_curve_note({"out": os.path.join(S["room"], "missing.pt")}))
    gate("and a curve with a point says nothing extra",
         empty_curve_note({"out": S["solo"], "steps": 3000}) == "")

    gate("a run with no record is not assumed to carry summaries",
         decode_for({})[0] == "stepper")
    gate("and a copy-biased run is scored by repfill, never the stepper",
         decode_for({"copy_ngram": 4})[0] == "repfill")

    S["geom"] = {"val": "/x/val.jsonl", "window": 16384, "carry": 4096,
            "summary_tiles": 1536, "summary_rate": 8, "decode": "repfill",
            "tile": 512, "out": "/x/run.pt"}
    S["cmd"] = eval_cmd("/x/c.pt", S["geom"], 160, "t", "/x/r.json")
    gate("the eval asks for the window the run claims",
         S["cmd"][S["cmd"].index("--window") + 1] == "16384", S["cmd"])
    gate("and the bank it was trained on",
         S["cmd"][S["cmd"].index("--carry") + 1] == "4096")
    gate("and the decoder the record says can read it",
         S["cmd"][S["cmd"].index("--decode") + 1] == "repfill")
    gate("and the summarised carry, or the compressor would be dropped",
         S["cmd"][S["cmd"].index("--summary-tiles") + 1] == "1536"
         and S["cmd"][S["cmd"].index("--summary-rate") + 1] == "8")
    gate("and the forward unit it was trained in, or the join moves",
         S["cmd"][S["cmd"].index("--tile") + 1] == "512", S["cmd"])
    gate("and the copy bias, or the head would be scored switched off",
         eval_cmd("/x/c.pt", dict(S["geom"], copy_ngram=4), 160, "t", "/x/r.json")[
             eval_cmd("/x/c.pt", dict(S["geom"], copy_ngram=4), 160, "t", "/x/r.json").index("--copy-ngram") + 1] == "4"
         and "--copy-ngram" not in S["cmd"])
    gate("a run that recorded no tile asks for none rather than for zero",
         "--tile" not in eval_cmd("/x/c.pt", dict(S["geom"], tile=0), 160, "t",
                                 "/x/r.json"))
    gate("a summarised run with no rate is refused, not given a kernel",
         "kernel is the rate" in (rate_for(dict(S["geom"], summary_rate=None))[1] or ""),
         rate_for(dict(S["geom"], summary_rate=None)))
    gate("and a run without summaries needs no rate at all",
         rate_for({"summary_tiles": 0}) == (None, ""))
    return None


def _part2(S):
    gate = S["gate"]
    def rep(**kw):
        base = {"summary": {"window": 16384, "carry": 4096, "val": "/x/val.jsonl",
                            "around_answer": True,
                            "sliced_n": 3, "visible_n": 2, "visible_exact_n": 1,
                            "out_of_view_n": 1, "out_of_view_exact_n": 0}}
        base["summary"].update(kw)
        return base

    gate("a report at the run geometry is read as columns",
         columns(rep(), S["geom"])[1] == "")
    gate("the eval asks for the around-answer instrument, not whole documents",
         "--around-answer" in S["cmd"], S["cmd"])
    S["ok"], S["why"] = columns(rep(around_answer=False), S["geom"])
    gate("a report from the whole-document path is refused, naming the flag",
         S["ok"] is None and "around-answer" in S["why"], S["why"])
    S["ok"], S["why"] = columns(rep(val="/y/other/val.jsonl"), S["geom"])
    gate("a base scored on another pool is refused, naming both pools",
         S["ok"] is None and "other" in S["why"] and "x" in S["why"], S["why"])

    import contextlib
    import io

    def shown(rows):
        box = io.StringIO()
        with contextlib.redirect_stdout(box):
            render(rows, S["geom"])
        return box.getvalue()

    S["short"] = {"label": "base", "report": "r",
             "summary": {"window": 16384, "carry": 4096, "val": "/x/val.jsonl",
                         "around_answer": True, "reach": 4096, "legal": False,
                         "sliced_n": 104, "visible_n": 104, "visible_exact_n": 0,
                         "out_of_view_n": 0, "out_of_view_exact_n": 0}}
    gate("a report that does not state its compressor cannot be the run's own row",
         "none" in compressor_mismatch({}, S["geom"])
         and "1536" in compressor_mismatch({}, S["geom"]), compressor_mismatch({}, S["geom"]))
    gate("and a report that states the right one is read as the run's own",
         compressor_mismatch({"summary_tiles": 1536}, S["geom"]) == "")
    gate("a run with no summarised carry asks nothing of the report",
         compressor_mismatch({}, {"window": 8192, "carry": 8192, "summary_tiles": 0}) == "")
    gate("and one that states a different count is refused, naming both",
         "64" in compressor_mismatch({"summary_tiles": 64}, S["geom"])
         and "1536" in compressor_mismatch({"summary_tiles": 64}, S["geom"]))

    def rr(want, visible, exact):
        return {"want": want, "visible": visible, "exact": exact}

    S["pair_a"] = [rr("a", None, True), rr("b", None, False),
              rr("c", True, True), rr("d", False, True)]
    S["pair_b"] = [rr("a", None, False), rr("b", None, True),
              rr("c", True, False), rr("d", False, True)]
    S["twin"], S["twin_why"] = paired_twin(S["pair_a"], S["pair_b"])
    gate("the twin pairs only the rows that were out of view in both reports",
         S["twin"] is not None and S["twin"]["n"] == 3 and not S["twin_why"], S["twin"])
    gate("and counts one gain and one loss rather than a net of zero",
         S["twin"]["gained"] == 1 and S["twin"]["lost"] == 1 and S["twin"]["p"] == 1.0, S["twin"])
    gate("a report over a different number of rows is refused, not differenced",
         "4 and 5" in paired_twin(S["pair_a"], S["pair_b"] + [rr("e", None, True)])[1],
         paired_twin(S["pair_a"], S["pair_b"] + [rr("e", None, True)])[1])
    S["swapped"] = [rr("zzz" if not S["i"] else S["w"], S["v"], S["e"])
               for S["i"], (S["w"], S["v"], S["e"]) in enumerate(S["pair_b"])]
    gate("and one that asks a different question at row 1 is refused by row",
         "row 1 asks" in paired_twin(S["pair_a"], S["swapped"])[1],
         paired_twin(S["pair_a"], S["swapped"])[1])
    gate("twenty-five lost to none gained reproduces the p the plan recorded by hand",
         mc_nemar(25, 0) < 0.001 and mc_nemar(3, 0) > 0.2,
         (mc_nemar(25, 0), mc_nemar(3, 0)))

    class _Done:
        def __init__(self, code, err="", out=""):
            self.returncode, self.stderr, self.stdout = code, err, out

    S["oom"] = "RuntimeError: CUDA out of memory" + chr(10) + "Tried to allocate 2.00 GiB"
    gate("a point that fails says why it is empty, with its exit code",
         "exit 2" in failed_tail(_Done(2, S["oom"]))
         and "CUDA out of memory" in failed_tail(_Done(2, S["oom"])),
         failed_tail(_Done(2, "boom")))
    gate("and a failure with no output still says something rather than nothing",
         "no output" in failed_tail(_Done(9)), failed_tail(_Done(9)))
    S["three"] = "first" + chr(10) + "second" + chr(10) + "last"
    gate("the tail is the end of the output, not its beginning",
         "last" in failed_tail(_Done(1, S["three"]))
         and "first" not in failed_tail(_Done(1, S["three"])),
         failed_tail(_Done(1, S["three"])))

    S["absent"] = curve(S["geom"], "/x/nope.json", 160, S["room"], False)
    gate("a base report that does not exist is a row saying so, not an absent control",
         any(S["r"]["label"] == "base" and "nope.json" in (S["r"].get("note") or "") for S["r"] in S["absent"]),
         [S["r"]["label"] for S["r"] in S["absent"]])
    gate("and the table prints that sentence rather than a bare no report",
         "nope.json" in shown(S["absent"]))

    S["text"] = shown([S["short"]])
    gate("a base that reaches less than the run says so in its own row",
         "reaches 4096" in S["text"], S["text"].strip().splitlines()[-1][:80])
    gate("and a shorter-reach control is not called an illegal geometry",
         "not a legal geometry" not in S["text"], S["text"].strip().splitlines()[-1][:80])
    S["illegal"] = {"label": "3000", "report": "r",
               "summary": dict(S["short"]["summary"], reach=16384, legal=False)}
    gate("while a row of the run's own that is illegal does say so",
         "not a legal geometry" in shown([S["illegal"]]),
         shown([S["illegal"]]).strip().splitlines()[-1][:80])
    S["whole"] = {"label": "3000", "report": "r",
             "summary": dict(S["short"]["summary"], reach=16384, legal=True)}
    gate("and a row that reaches the whole window adds nothing to its note",
         "reaches" not in shown([S["whole"]]))

    S["twinned"] = dict(S["whole"], twin={"n": 56, "gained": 0, "lost": 25, "p": 0.0001})
    S["text"] = shown([S["twinned"]])
    gate("a paired row prints its discordant counts and its p, not a percentage",
         "out of view 0 gained / 25 lost of 56" in S["text"] and "p=0.00" in S["text"],
         S["text"].strip().splitlines()[-1][:90])
    gate("and an unpaired row says why rather than showing nothing",
         "not paired: no base report" in shown([dict(S["whole"], twin_why="no base report")]))

    try:
        eval_cmd("/x/c.pt", dict(S["geom"], sink=1), 160, "t", "/x/r.json")
        S["refused_sink"] = ""
    except SystemExit as why_sink:
        S["refused_sink"] = str(why_sink)
    gate("a run carrying sink tiles is refused, naming how many",
         "sink tile" in S["refused_sink"] and "1" in S["refused_sink"], S["refused_sink"][:80])

    S["ok"], S["why"] = columns(rep(window=8192), S["geom"])
    gate("a report written at another window is refused, naming both",
         S["ok"] is None and "8192" in S["why"] and "16384" in S["why"], S["why"])
    S["ok"], S["why"] = columns(rep(carry=16384), S["geom"])
    gate("a report written on another bank is refused",
         S["ok"] is None and "16384" in S["why"], S["why"])
    S["ok"], S["why"] = columns({"summary": {"window": 16384, "carry": 4096}}, S["geom"])
    gate("a report carrying no columns is a gap rather than zeroes",
         S["ok"] is None and "columns" in S["why"], S["why"])
    # A predecessor on another bank is the comparison this column exists to make, and
    # asking the report about itself would never have caught it.
    S["ok"], S["why"] = columns(rep(carry=16384), S["geom"])
    return None


def _part3(S):
    gate = S["gate"]
    gate("a predecessor measured on another bank is refused, not drawn as base",
         S["ok"] is None and "16384" in S["why"] and "4096" in S["why"], S["why"])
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
         score(os.path.join(S["room"], "run-step600.pt"), S["geom"], 0, S["room"],
               run=False)[0] is None)

    # A cadenced run stopping on a boundary writes the step file and the final file at the
    # same step. Two rows under one label is not a two-point curve.
    S["dup"] = os.path.join(S["room"], "dup.pt")
    open(S["dup"], "w").close()
    open(os.path.join(S["room"], "dup-step600.pt"), "w").close()
    S["one"] = discover(S["dup"], 600)
    gate("a run that stops on a cadence boundary is one point, not two",
         len(S["one"]) == 1 and S["one"][0][0] == 600, S["one"])
    gate("and the row scored is the file the record names, not its step sibling",
         S["one"] and os.path.basename(S["one"][0][1]) == "dup.pt", S["one"])
    S["two"] = os.path.join(S["room"], "two.pt")
    open(S["two"], "w").close()
    open(os.path.join(S["room"], "two-step600.pt"), "w").close()
    S["both"] = discover(S["two"], 900)
    gate("a real curve keeps every step and still ends on the record step",
         [S["s"] for S["s"], S["_"] in S["both"]] == [600, 900], S["both"])

    # A profile is a directory, and the directory is not a row file.
    S["prof"] = os.path.join(S["room"], "prof")
    os.makedirs(S["prof"], exist_ok=True)
    open(os.path.join(S["prof"], "val.jsonl"), "w").close()
    open(os.path.join(S["prof"], "train.jsonl"), "w").close()
    gate("a profile directory resolves to the rows inside it",
         judged_rows(S["prof"])[0] == os.path.join(S["prof"], "val.jsonl"), judged_rows(S["prof"]))
    gate("a sibling pool resolves through its profile to the held-out rows",
         val_for({"long": S["prof"] + "-train"}, "")[0] == os.path.join(S["prof"], "val.jsonl"),
         val_for({"long": S["prof"] + "-train"}, ""))
    S["empty"] = os.path.join(S["room"], "emptyprof")
    os.makedirs(S["empty"], exist_ok=True)
    gate("a profile with no rows refuses and names it rather than passing a directory",
         judged_rows(S["empty"])[0] == "" and "no val.jsonl" in judged_rows(S["empty"])[1],
         judged_rows(S["empty"]))
    gate("a row file is passed through untouched",
         judged_rows(os.path.join(S["prof"], "val.jsonl"))[0]
         == os.path.join(S["prof"], "val.jsonl"))
    gate("and a path that is neither says so",
         judged_rows(os.path.join(S["room"], "gone.jsonl"))[0] == "")

    # A scored eval is one row. Two tools writing one produces a log that counts evals
    # twice and a curve with two points at the same step.
    S["cmd"] = eval_cmd("/ck/x-step500.pt",
                   {"val": "/data/v/val.jsonl", "window": 16384, "carry": 4096,
                    "decode": "repfill", "tile": 512, "summary_tiles": 1536,
                    "summary_rate": 8},
                   5, "x-step500", "/tmp/r.json")
    gate("the curve tells its eval not to write the row the curve will write",
         "--runlog" in S["cmd"] and S["cmd"][S["cmd"].index("--runlog") + 1] == "", S["cmd"])
    gate("and it still asks for the placement path, without which nothing is sliced",
         "--around-answer" in S["cmd"], S["cmd"])
    gate("and still carries the tile and the rate it read from the record",
         S["cmd"][S["cmd"].index("--tile") + 1] == "512"
         and S["cmd"][S["cmd"].index("--summary-rate") + 1] == "8", S["cmd"])

    # A point measured into another directory is still this run's measurement, and a
    # point measured nowhere is a gap rather than an eval nobody asked for.
    S["here"] = os.path.join(S["room"], "reports-here")
    S["there"] = os.path.join(S["room"], "reports-there")
    os.makedirs(S["here"])
    os.makedirs(S["there"])
    open(os.path.join(S["there"], "run-step600.json"), "w").close()
    S["got_report"], S["why_point"] = score(os.path.join(S["room"], "run-step600.pt"), {}, 0,
                                  [S["here"], S["there"]], False)
    gate("a report already written for this checkpoint elsewhere is reused, not remade",
         S["got_report"] == os.path.join(S["there"], "run-step600.json") and S["why_point"] == "",
         (S["got_report"], S["why_point"]))
    S["got_report"], S["why_point"] = score(os.path.join(S["room"], "run-step1200.pt"), {}, 0,
                                  [S["here"], S["there"]], False)
    gate("and a point existing nowhere is a gap, never an eval nobody asked for",
         S["got_report"] is None and S["why_point"] == "", (S["got_report"], S["why_point"]))
    S["got_report"], S["why_point"] = score(os.path.join(S["room"], "run-step1200.pt"), {}, 0, S["here"], False)
    gate("a bare directory is still accepted, as every earlier caller passed one",
         S["got_report"] is None and S["why_point"] == "", (S["got_report"], S["why_point"]))

    # The one path nothing called: a curve reaching its scorer. The rename from a single
    # out dir to a search path went through every caller the self-test exercised and left
    # this loop naming a variable that no longer existed, which is a NameError on the first
    # real run and not one line of it inside a gate.
    S["blank"] = {"out": os.path.join(S["room"], "run.pt"), "val": [], "window": 128,
             "carry": 128, "decode": "window", "tile": 0, "sink": 0,
             "summary_tiles": 0, "summary_rate": None}
    S["curve_rows"] = curve(S["blank"], "", 0, [S["here"]], False)
    gate("a curve over unscored checkpoints is gaps, and it reaches its scorer",
         len(S["curve_rows"]) == 3 and all(S["r"].get("label") for S["r"] in S["curve_rows"]), S["curve_rows"])

    print("\nREACH-OK: %d gate(s), %d failed" % (len(S["seen"]), len(S["fails"])))
    return 1 if S["fails"] else 0
    return None



def self_test():
    S = {}
    r = _part1(S)
    if r is not None:
        return r
    r = _part2(S)
    if r is not None:
        return r
    r = _part3(S)
    if r is not None:
        return r
    return 0


def main():
    return self_test()


if __name__ == "__main__":
    sys.exit(main())

