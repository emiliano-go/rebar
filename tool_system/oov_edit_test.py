#!/usr/bin/env python3
"""The edit-frame copy control: its invariant, and an instrument that can fail.

`oov_edit.py` adds the half the copy control was missing - edits and deletes of
values the model was never taught. The measurement it produces is only as good as
two things, so both are gated here rather than trusted.

The first is the invariant. Every value must be outside the corpus's own lists and
outside the training pool, or a "copy" is a recall and the column means nothing.
The second is the instrument. A metric that reports copying must read 100% on a
decoder that returns the text, 0% on one that returns nothing, and 0% on one that
writes a memorised item in place of the new one - and that last case must show up
in its own column, because a decoder that substitutes a known item in a delete is
proposing to remove something the person never mentioned.

No model is loaded: the three decoders are known-answer stubs, which is the point
of having them.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAINING = os.path.abspath(os.path.join(HERE, "..", "training"))
if TRAINING not in sys.path:
    sys.path.insert(0, TRAINING)

import oov_edit as E  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def main():
    print("oov-edit: an edit frame for the copy question, and an instrument that "
          "can fail")
    rows = [json.loads(line) for line in open(E.OUT, encoding="utf-8")]
    kinds = {}
    for row in rows:
        kinds[row.get("kind")] = kinds.get(row.get("kind"), 0) + 1

    # 1. the control holds both frames, in equal number
    gate("the control has edits and deletes",
         kinds.get("oov-edit") == 30 and kinds.get("oov-delete") == 30, kinds)

    # 2. the invariant: no value is one the model could have been taught
    trained = set()
    for values in E.O.TRAINED.values():
        trained.update(w.lower() for w in values)
    trained.update(w.lower() for w in E.O.TRAIN["a"])
    leaked = sorted({r["value"] for r in rows} & trained)
    gate("no value in the control was taught", not leaked, leaked)

    # 3. every row actually carries its value, in the sentence and in the target
    missing = [r["text"] for r in rows
               if r["value"].lower() not in r["text"].lower()
               or r["value"].lower() not in r["target"].lower()]
    gate("every row names its value in the sentence and the target",
         not missing, missing[:3])

    # 4. the instrument on three decoders whose answers are known
    echo = E.score(rows, E.stub("echo"))
    gate("a decoder that returns the text copies every value",
         echo["copied_pct"] == 100.0, echo["copied_pct"])
    nothing = E.score(rows, E.stub("none"))
    gate("a decoder that returns nothing copies none",
         nothing["copied_pct"] == 0.0, nothing["copied_pct"])
    gate("and is counted as declining rather than as substituting",
         nothing["declined_pct"] == 100.0 and nothing["named_other_pct"] == 0.0,
         (nothing["declined_pct"], nothing["named_other_pct"]))
    swapped = E.score(rows, E.stub("substitute"))
    gate("a decoder that writes a memorised item copies none",
         swapped["copied_pct"] == 0.0, swapped["copied_pct"])
    gate("and the substitution is counted in its own column",
         swapped["named_other_pct"] == 100.0, swapped["named_other_pct"])

    # 5. the same seed draws the same control, and a different seed does not
    again = E.build(len(rows), 7)
    gate("the same seed draws the same control", again == rows)
    other = E.build(len(rows), 8)
    gate("and a different seed draws a different one", other != rows)

    print("OOVEDIT-%s: %d gate(s) failed"
          % ("OK" if not FAILS else "FAIL", len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
