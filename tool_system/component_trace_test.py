#!/usr/bin/env python3
"""Component trace and the opt-in rerank stages.

The failure this pins: a neural arm can be enabled and still never run, and a
run that only reports its score cannot tell the two apart. The trace records
one line per activation, and the rerank stages must be exact no-ops when they
are off (the deterministic order is the fallback, never an error).

Run: python3 tool_system/component_trace_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from organ import component_trace as CT  # noqa: E402
from organ.consumer import consumer_text as T  # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-58s got %r want %r" % (name, got, want))
    else:
        print("ok   %-58s %r" % (name, got))


check("the trace is off by default", CT.enabled(), False)
CT.note("cq_rerank", outcome="ran")  # no env: must not raise

out = tempfile.mkdtemp(prefix="component_")
os.environ["REBAR_OBSERVE"], os.environ["REBAR_OBSERVE_DIR"] = "info,consumer=trace", out
try:
    check("the trace turns on at consumer=trace", CT.enabled(), True)
    CT.note("cq_rerank", outcome="ran")
    CT.note("cq_rerank", outcome="ran")
    CT.note("engram", outcome="ran")
    check("activations aggregate per component",
          CT.counts(os.path.join(out, "component.jsonl")), {"cq_rerank": 2, "engram": 1})
finally:
    del os.environ["REBAR_OBSERVE"], os.environ["REBAR_OBSERVE_DIR"]

spans = [("alpha beta", "a.md"), ("beta gamma", "b.md")]
for name in ("REBAR_CQ_RERANK", "REBAR_ENGRAM_ENABLE"):
    os.environ.pop(name, None)
check("CQ rerank is a no-op when off",
      T._neural_rerank("beta", spans), spans)
check("engram rerank is a no-op when off",
      T._engram_rerank("beta", spans), spans)

print("COMPONENT-TRACE %s" % ("PASS" if not fail else "FAIL (%d)" % fail))
sys.exit(1 if fail else 0)
