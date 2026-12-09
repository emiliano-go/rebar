#!/usr/bin/env python3
"""Gates for the one writer every instrument in this program reads.

The ledger is not a log of convenience. `skill_curve` finds a run's checkpoints through
it, `stage_verdict` reads a gate's ruling out of it, and the turn protocol this plan runs
under begins by reading its tail. Six writers each appended with their own three lines of
open, encode and close, and the contract had already drifted into six: the evals, the
gates and the copy-ceiling rows said `kind`, the training record said `event`, and no row
in the ledger carried that second name at all - so a reader asking one question saw every
eval and no training run, and a reader asking the other saw nothing across 155 rows.

What is checked here is the contract rather than the formatting:

  1. A record has to say what it is and when it happened, and a writer that forgets is
     told which field is missing instead of filing a row nothing can find.
  2. A kind outside the closed set is refused, because a new kind of record changes what
     the log can answer and is a decision rather than a string at a call site.
  3. An empty path writes nothing, which is how every caller switches the log off.
  4. Two appends are two lines, each reading back as what was passed in.
  5. A value containing a newline still produces one line, or every reader downstream
     counts more rows than the log has.
  6. An unwritable path raises, because a record dropped in silence is the failure this
     module exists to prevent.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ledger  # noqa: E402

CHECKED = []
FAILS = []


def gate(name, ok, detail=None):
    CHECKED.append(name)
    print("  %-66s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def refusal(record, path):
    """The message a bad record is refused with, or empty if it was written."""
    try:
        ledger.append(record, path)
        return ""
    except ValueError as why:
        return str(why)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "runs.jsonl")

        said = refusal({"at": "2026-12-09T13:00:00-0300"}, path)
        gate("a record that does not say what it is is refused",
             said.startswith("a ledger record has to carry kind"), said)

        said = refusal({"kind": "eval"}, path)
        gate("a record that does not say when it happened is refused",
             said.startswith("a ledger record has to carry at"), said)

        said = refusal({"kind": "wat", "at": "2026-12-09T13:00:00-0300"}, path)
        gate("an unknown kind is refused and the known ones are named",
             "wat" in said and "start" in said and "eval" in said, said)

        gate("three refusals wrote nothing at all", not os.path.exists(path))

        gate("a log that is switched off writes nothing and returns nothing",
             ledger.append({"kind": "eval", "at": "x"}, "") is None)

        first = ledger.append({"kind": "eval", "at": "2026-12-09T13:00:00-0300",
                               "tag": "one"}, path)
        second = ledger.append({"kind": "gate", "at": "2026-12-09T13:00:01-0300",
                                "tag": "two"}, path)
        with open(path, encoding="utf-8") as handle:
            lines = [line for line in handle.read().splitlines() if line.strip()]
        gate("two appends are two lines that read back in order",
             [json.loads(line)["tag"] for line in lines] == ["one", "two"], lines)
        gate("the record comes back, so a caller can print what it recorded",
             (first or {}).get("tag") == "one" and (second or {}).get("tag") == "two")

        ledger.append({"kind": "eval", "at": "2026-12-09T13:00:02-0300",
                       "note": "a\nb"}, path)
        with open(path, encoding="utf-8") as handle:
            lines = [line for line in handle.read().splitlines() if line.strip()]
        gate("a value with a newline in it is still one line",
             len(lines) == 3 and json.loads(lines[-1])["note"] == "a\nb", lines)

        try:
            ledger.append({"kind": "eval", "at": "x"},
                          os.path.join(tmp, "no-such-dir", "runs.jsonl"))
            raised = False
        except OSError:
            raised = True
        gate("an unwritable path raises rather than dropping the record", raised)

    gate("the closed set holds a training run's two events and three single rows",
         sorted(ledger.KINDS) == ["copy-ceiling", "end", "eval", "gate", "start"],
         ledger.KINDS)

    if FAILS:
        print("LEDGER-FAILED: %d of %d gate(s)" % (len(FAILS), len(CHECKED)))
        return 1
    print("LEDGER-OK: %d gate(s), 0 failed" % len(CHECKED))
    return 0


if __name__ == "__main__":
    sys.exit(main())
