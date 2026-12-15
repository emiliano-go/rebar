"""Gates for the driver that turns three measurements into one verdict.

The driver exists because the sequence was transcribed by hand three times and
the transcription is where a verdict goes wrong without printing an error:

  1. A command built for the wrong interpreter fails on its first step, which
     reads as a broken model rather than a broken command. The venv holds torch
     and this suite does not, so the default has to be the venv's python.
  2. `--around-answer` decides which 400 rows are scored. Dropping it measures a
     different question than the reference answered, and the numbers still look
     like numbers.
  3. A short figure of 0.0 fails every stage that reads it, so a report with no
     rate must yield None rather than a measurement.
  4. A stage that could not be measured is not a stage that failed. The driver
     returns the gate's own code - 0, 1, 2 - and 3 when it never got there.

Every gate here is a string or a fixture, so nothing loads a model.
"""
import json
import os
import subprocess
import sys
import tempfile

TRAIN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TRAIN)

import stage_verdict as V  # noqa: E402

FAILS = []
CHECKED = []


def gate(name, ok, detail=None):
    CHECKED.append(name)
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       %s" % repr(detail)[:300])


def flag(argv, name):
    """The value after a flag, or None. A missing flag and an empty one differ."""
    return argv[argv.index(name) + 1] if name in argv else None


def main():
    ckpt = "/data/ornith-byte/xctx/s4-win/w512-share50-s2400.pt"
    ref = "/data/ornith-byte/xctx/read400-s2b.json"

    # 1. the interpreter, which is not necessarily this process's
    gate("the measurements run under the venv when it exists",
         V.interpreter() == V.VENV if os.path.exists(V.VENV) else True,
         V.interpreter())
    gate("and an explicit interpreter wins over the default",
         V.interpreter("/some/python") == "/some/python")

    first = V.intent_args(ckpt, "/tmp/x-intent.json", "t", 200)
    second = V.window_args(ckpt, "/tmp/x-read.json", "t", 512, 0, 400)
    third = V.gate_args("/tmp/x-read.json", ref, 20.5, 9.0, "t")

    # 2. what each command is asked to do
    gate("the short measurement carries the checkpoint",
         flag(first, "--ckpt") == ckpt)
    gate("and writes the report the driver later reads",
         flag(first, "--out") == "/tmp/x-intent.json")
    gate("the reading measurement carries the checkpoint",
         flag(second, "--ckpt") == ckpt)
    gate("and keeps --around-answer, which decides which rows are scored",
         "--around-answer" in second)
    gate("and takes its window from the argument",
         flag(second, "--window") == "512")
    gate("and defaults the carried keys to the window",
         flag(second, "--carry") == "512", second)
    gate("and scores the rows the reference was scored on",
         flag(second, "--val") == V.VAL400)
    gate("the ruling carries the reference report",
         flag(third, "--reference") == ref)
    gate("and the report under test", flag(third, "--report") == "/tmp/x-read.json")
    gate("and the short figure it was given", flag(third, "--short-pct") == "20.500")
    gate("and the floor it has to clear",
         flag(third, "--short-floor-pct") == "9.000")
    gate("and is filed under the same tag as the measurements",
         flag(third, "--tag") == "t" == flag(second, "--tag"))

    # 3. the short figure, which must not invent a measurement
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "good.json")
        with open(good, "w", encoding="utf-8") as handle:
            json.dump({"exact_pct": 20.5, "rows": []}, handle)
        bare = os.path.join(tmp, "bare.json")
        with open(bare, "w", encoding="utf-8") as handle:
            json.dump({"rows": []}, handle)
        junk = os.path.join(tmp, "junk.json")
        with open(junk, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        gate("a report's exact rate is read, not assumed",
             V.short_pct_of(good) == 20.5)
        gate("a report with no rate yields None rather than 0.0",
             V.short_pct_of(bare) is None)
        gate("a missing report yields None", V.short_pct_of(junk) is None)
        gate("and so does a path that is not there",
             V.short_pct_of(os.path.join(tmp, "absent.json")) is None)

    # 4. the exit code separates "failed" from "not measured"
    gate("an unmeasured stage exits 3, not 1",
         V.exit_for(None, False) == 3 and V.exit_for(1, False) == 3)
    gate("a measured stage passes the gate's own code through",
         [V.exit_for(code, True) for code in (0, 1, 2)] == [0, 1, 2])

    # 5. the tag, so two stages cannot file one history
    gate("the tag is derived from the checkpoint when none is given",
         V.tag_for(ckpt) == "gate-w512-share50-s2400", V.tag_for(ckpt))
    gate("and a given tag is kept", V.tag_for(ckpt, "mine") == "mine")

    # 6. the preview is a preview: it prints the commands and rules on nothing
    out = subprocess.run(
        [sys.executable, os.path.join(TRAIN, "stage_verdict.py"),
         "--ckpt", ckpt, "--reference", ref, "--dry-run"],
        capture_output=True, text=True)
    lines = [l_ for l_ in out.stdout.splitlines() if l_.strip().startswith("$")]
    gate("a dry run exits 0", out.returncode == 0, out.stderr[-300:])
    gate("and prints exactly three commands", len(lines) == 3, lines)
    gate("with no short figure invented for the ruling",
         "<read from" in lines[-1] if lines else False, lines[-1:] if lines else [])

    print("STAGE-VERDICT-OK: %d gate(s), %d failed"
          % (len(CHECKED), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
