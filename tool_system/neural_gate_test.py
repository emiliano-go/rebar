#!/usr/bin/env python3
"""Neural calibration gate: template parsing, agreement and fallback.

The failure this pins: the pointer-copy head realizes "According to the
evidence, the answer is Sweden." around a correct value, and the wrapper alone
turns EM 1 into 0 (and made the fused-answer policy refuse a correct count).
The gate must read the slot, keep a change only when it agrees with the rules
answer, and fall back otherwise.

Run: python3 tool_system/neural_gate_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import neural_gate as G  # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-58s got %r want %r" % (name, got, want))
    else:
        print("ok   %-58s %r" % (name, got))


check("the realization template is stripped to its slot",
      G.strip_realization("According to the evidence, the answer is Sweden."),
      "Sweden")
check("based on the evidence is the same template",
      G.strip_realization("Based on the evidence, the answer is 21 July 2023."),
      "21 July 2023")
check("plain text is unchanged",
      G.strip_realization("Lean Startup"), "Lean Startup")
check("normalization folds case and articles",
      G.normalize("The Lean Startup"), "lean startup")

old = os.environ.get(G.ENV)
try:
    os.environ[G.ENV] = "agree"
    check("an agreeing change is kept",
          G.decide("Sweden", "According to the evidence, the answer is Sweden."),
          (True, "agreement"))
    check("an empty proposal does not erase an answer",
          G.decide("3", ""), (False, "empty proposal"))
    check("a disagreeing change is discarded",
          G.decide("Sweden", "Norway"), (False, "disagrees with the rules answer"))
    check("a grounded fill of an abstention is kept",
          G.decide("", "Belgium", span_text="Amala Paul is a citizen of Belgium.",
                   base_abstained=True)[0], True)
    check("an ungrounded fill of an abstention is discarded",
          G.decide("", "Belgium", span_text="nothing about that here.",
                   base_abstained=True)[0], False)
    check("a grounded but non-entity fill is discarded",
          G.decide("", "according to the evidence", span_text="according to the evidence",
                   base_abstained=True)[0], False)
    os.environ[G.ENV] = "off"
    check("the gate can be switched off", G.decide("Sweden", "Norway")[0], True)
finally:
    if old is None:
        os.environ.pop(G.ENV, None)
    else:
        os.environ[G.ENV] = old

print("NEURAL-GATE %s" % ("PASS" if not fail else "FAIL (%d)" % fail))
sys.exit(1 if fail else 0)
