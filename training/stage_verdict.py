"""One command that produces a stage's verdict, so nobody transcribes three.

A reading gate needs three measurements in a fixed order: the short skill the
stage has to hold (`eval_intent`), the reading column it has to move
(`eval_window`, over the same rows the reference was scored on), and the
comparison itself (`stage_gate`). Written as prose in the plan that is three
commands, five paths and a number to carry between them - and the carrying is
where a verdict goes wrong quietly. A stale report path compares a stage against
the wrong reference, a missing `--around-answer` moves the column it is read
from, and a mistyped short figure either passes a stage that lost the skill or
fails one that held it. None of those print an error; they print a verdict.

So the sequence is a program with the paths derived from a checkpoint and a
reference report. It exits with the gate's own code - 0 pass, 1 fail, 2 unknown
- and with 3 when it never reached the gate, because a stage that could not be
measured has not failed, and that is the one distinction a ladder cannot afford
to blur.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = "/data/ornith-byte/xctx"
VAL400 = "/data/ornith-byte/longctx/v3-read400/val.jsonl"
INTENT_VAL = "/data/ornith-byte/intent/val.jsonl"
RUNLOG = "/data/ornith-byte/xctx/runs.jsonl"
_VENV_CAND = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "accroresolv", ".venv", "bin", "python")
VENV = os.environ.get("REBAR_VENV") or (_VENV_CAND if os.path.exists(_VENV_CAND) else sys.executable)


def interpreter(given=None):
    """The interpreter the measurements need, which is not this one.

    torch lives in the venv and this module is often launched by the repository's
    own python, so defaulting to `sys.executable` builds a command that fails on
    its first step - a broken verdict that reads like a broken model.
    """
    if given:
        return given
    if os.path.exists(VENV):
        return VENV
    return sys.executable


def stem(path):
    """A checkpoint's name without its directory or extension."""
    return os.path.splitext(os.path.basename(path))[0]


def tag_for(ckpt, given=None):
    """The tag both reports and the ruling are filed under."""
    return given or ("gate-" + stem(ckpt))


def intent_args(ckpt, out, tag, limit, val=INTENT_VAL, runlog=RUNLOG,
                python=None):
    """The short-skill measurement: the columns a window change most threatens."""
    return [interpreter(python), os.path.join(HERE, "eval_intent.py"),
            "--ckpt", ckpt, "--val", val, "--limit", str(limit),
            "--out", out, "--tag", tag + "-intent", "--runlog", runlog]


def window_args(ckpt, out, tag, window, carry, limit, val=VAL400, device="auto",
                runlog=RUNLOG, python=None):
    """The reading measurement, on the rows the reference was scored on.

    `--around-answer` is not optional here: it is what puts the document window
    around the answer instead of around the end of the file, and without it the
    column measures a different question than the reference answered.
    """
    return [interpreter(python), os.path.join(HERE, "eval_window.py"),
            "--ckpt", ckpt, "--val", val, "--window", str(window),
            "--carry", str(carry or window), "--around-answer",
            "--limit", str(limit), "--device", device,
            "--out", out, "--tag", tag, "--runlog", runlog]


def gate_args(report, reference, short_pct, floor, tag, runlog=RUNLOG,
              python=None):
    """The comparison, against a reference report rather than a remembered number."""
    return [interpreter(python), os.path.join(HERE, "stage_gate.py"),
            "--report", report, "--reference", reference,
            "--short-pct", "%.3f" % short_pct,
            "--short-floor-pct", "%.3f" % floor,
            "--tag", tag, "--runlog", runlog]


def short_pct_of(path):
    """The exact rate from an intent report, or None if it cannot be read.

    None rather than 0.0 for a missing field or file: a zero passes as a
    measurement and fails every stage that reads it, and the difference between
    "this stage kept 0% of the skill" and "this report is not an intent report"
    decides whether a run is judged or re-run.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, ValueError):
        return None
    rate = report.get("exact_pct")
    return float(rate) if isinstance(rate, (int, float)) else None


def exit_for(gate_code, measured):
    """The driver's code: the gate's own, or 3 if the gate was never reached."""
    if not measured:
        return 3
    return 0 if gate_code is None else int(gate_code)


def run(argv):
    """Run one step in this process's stdout, so the caller's log keeps it all."""
    print("  $ %s" % " ".join(argv), flush=True)
    return subprocess.call(argv)


def main():
    ap = argparse.ArgumentParser(
        description="measure a checkpoint twice and rule on it once")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--reference", required=True,
                    help="the report of the stage to beat")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--carry", type=int, default=0,
                    help="carried keys; defaults to --window")
    ap.add_argument("--short-floor-pct", dest="floor", type=float, default=9.0,
                    help="the short skill the stage must hold, in percent")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--val", default=VAL400)
    ap.add_argument("--intent-val", dest="intent_val", default=INTENT_VAL)
    ap.add_argument("--intent-limit", dest="intent_limit", type=int, default=200)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", dest="out_dir", default=OUT_DIR)
    ap.add_argument("--runlog", default=RUNLOG)
    ap.add_argument("--python", default=None,
                    help="interpreter for the measurements; defaults to the venv")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="print the three commands and exit 0")
    a = ap.parse_args()

    tag = tag_for(a.ckpt, a.tag)
    intent_out = os.path.join(a.out_dir, stem(a.ckpt) + "-intent.json")
    read_out = os.path.join(a.out_dir, stem(a.ckpt) + "-read.json")
    first = intent_args(a.ckpt, intent_out, tag, a.intent_limit,
                        a.intent_val, a.runlog, a.python)
    second = window_args(a.ckpt, read_out, tag, a.window, a.carry, a.limit,
                         a.val, a.device, a.runlog, a.python)
    third = gate_args(read_out, a.reference, 0.0, a.floor, tag, a.runlog,
                      a.python)

    if a.dry_run:
        for argv in (first, second):
            print("  $ %s" % " ".join(argv))
        print("  $ %s" % " ".join(third[:6] + ["<read from %s>" % intent_out]
                                  + third[8:]))
        return 0

    print("verdict for %s against %s (%s)"
          % (a.ckpt, a.reference, tag), flush=True)
    print("1. the short skill", flush=True)
    if run(first) != 0:
        print("STAGE-VERDICT could not measure the short columns", flush=True)
        return exit_for(None, False)
    short = short_pct_of(intent_out)
    if short is None:
        print("STAGE-VERDICT no exact rate in %s" % intent_out, flush=True)
        return exit_for(None, False)
    print("   short %.1f%% against the %.1f%% floor" % (short, a.floor),
          flush=True)

    print("2. the reading column", flush=True)
    if run(second) != 0:
        print("STAGE-VERDICT could not measure reading", flush=True)
        return exit_for(None, False)

    print("3. the ruling", flush=True)
    third = gate_args(read_out, a.reference, short, a.floor, tag, a.runlog,
                      a.python)
    code = run(third)
    print("STAGE-VERDICT %s exit %d" % (tag, code), flush=True)
    return exit_for(code, True)


if __name__ == "__main__":
    raise SystemExit(main())
