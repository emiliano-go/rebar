"""Grounded-QA routing and the prose reader's coverage support gate.

Three contracts:

* interrogative routing names the answer shape instead of ``unknown`` for
  the ordinary wh-words, while every specialised shape keeps priority;
* the prose reader answers only from a sentence that carries enough of the
  question (the support gate), and abstains otherwise;
* the span finalizer passes a typed short answer through, reads a place from
  its own prepositional shape, and refuses a sentence with no shared subject.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
sys.path.insert(0, os.path.join(ROOT, "organ"))
sys.path.insert(0, os.path.join(ROOT, "model"))

from consumer_span import minimal_span  # noqa: E402
from consumer_text import qtype  # noqa: E402
from prose_reader import DEFAULT_TAU, read, support  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


def test_routing():
    cases = [
        ("Who were the Semuren?", "whatis"),
        ("Which theory explains the stripes?", "whatis"),
        ("How many moons does Mars have?", "count"),
        ("What year did the war end?", "date"),
        ("In what city was the treaty signed?", "whatis"),
        ("Why does ice float?", "whatis"),
        # specialised shapes keep priority over the open interrogatives
        ("Which file talks about the warranty?", "doc"),
        ("Which of these is supported?", "verify"),
        ("When did the meeting happen?", "date"),
        ("How much did the repair cost?", "money"),
        ("What is the name of my dentist?", "name"),
    ]
    unknown = 0
    for q, want in cases:
        got = qtype(q)
        gate("route %-52s -> %s" % (q[:52], want), got == want, got)
        unknown += got == "unknown"
    gate("no ordinary wh-question routes to unknown", unknown == 0, unknown)


def test_support_gate():
    q = "What city is the capital of France?"
    full = support(q, "The city of Paris is the capital of France.")
    half = support(q, "Paris is the capital.")
    none = support(q, "The treaty was signed in 1919.")
    gate("a sentence carrying every term has full support", full == 1.0, full)
    gate("a sentence carrying two of three terms is under tau",
         half < DEFAULT_TAU, half)
    gate("a sentence carrying none has zero support", none == 0.0, none)
    got = read(q, [("The city of Paris is the capital of France.", "p.txt")])
    gate("the reader answers from a fully supported sentence",
         bool(got) and got["value"] == "Paris", got)
    gate("the reader abstains under the gate",
         read(q, [("Paris is nice.", "p.txt")]) is None)


def test_span_finalizer():
    gate("a typed short answer passes through",
         minimal_span("How many people?", "five") == "five",
         minimal_span("How many people?", "five"))
    gate("a place is read from its own shape",
         minimal_span("Where was Ralph earl of?",
                      "**p.txt**\n\nRalph was earl of Hereford in 1050.")
         == "Hereford",
         minimal_span("Where was Ralph earl of?",
                      "**p.txt**\n\nRalph was earl of Hereford in 1050."))
    gate("a sentence with no shared subject abstains",
         minimal_span("Where is the center of economic activity?",
                      "**p.txt**\n\nSouthern California is a region.") is None)


def main():
    for fn in (test_routing, test_support_gate, test_span_finalizer):
        fn()
    print("\nQA-ROUTE-%s" % ("OK" if not fails else "FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
