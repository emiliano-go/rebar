"""The songe loop, measured with the real repair model.

songe_loop_test.py pins the mechanism with the decoder stubbed, because a suite
must not depend on weights. This measures the same loop with the checkpoint the
deployment actually ships, and reports the two numbers that decide whether the
loop is worth having:

  decodes   how many times the model is asked, per attempt
  ms        what a replayed answer costs against a decoded one

The script says SKIPPED and exits 0 when it cannot measure, and names which half
is missing: no checkpoint where the service looks for one, or no torch in the
interpreter it was run with. A measurement that cannot run is not a failure of
the code under it, but a traceback would suggest otherwise. Nothing here touches
an owner's store: the records are taught into a scratch directory.

    python tool_system/loop_measure_test.py          # skips without torch
    /path/to/venv/bin/python tool_system/loop_measure_test.py
"""

import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_DECODER"] = "1"
os.environ.pop("REBAR_CAPTURE", None)

import intent_decoder
# The measurement calls the engine's private fallback path, which the MCP
# proxy cannot expose; open the engine in this process (see engine_inproc).
import engine_inproc as tool_ctl

if not intent_decoder.runnable():
    if intent_decoder.available():
        why = "no torch in %s" % sys.executable
    else:
        why = ("no checkpoint at %s"
               % (os.environ.get("REBAR_INTENT_CKPT") or "the default path"))
    print("loop measure: SKIPPED - %s" % why)
    print("LOOP-MEASURE-SKIPPED")
    sys.exit(0)

ROOT = "/tmp/rebar_suites/loop_measure"
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

# count the calls without changing what the decoder does
CALLS = []
_real_decode = intent_decoder.decode


def counted(text, *a, **kw):
    CALLS.append(text)
    return _real_decode(text, *a, **kw)


intent_decoder.decode = counted

ctl = tool_ctl.ToolCtl(data=DATA)
ctl.handle("remember that my wifi is net5")
ctl.handle("i spent 25 on lunch on monday")

TEXT = "remebmer that my wifi is net5"      # one transposition of remember
ABSTAIN = {"status": "abstain", "reason": "no_action", "tool": "facts"}

rows = []
# the first decode in a process pays for the torch import and the checkpoint
# load, which is a property of starting rather than of asking. Warming both here
# keeps the comparison below about a decode, not about an import.
intent_decoder.decode("remember that my wifi is net5")
for attempt in range(3):
    CALLS.clear()
    t0 = time.perf_counter()
    r = ctl._intent_fallback(TEXT, dict(ABSTAIN))
    ms = (time.perf_counter() - t0) * 1000.0
    rows.append((attempt + 1, len(CALLS), r.get("status"),
                 r.get("proposed_by"), round(ms, 1),
                 str(r.get("proposal") or r.get("action") or "")[:40]))
    print("attempt %d  decodes %d  %-8s %-14s %6.1f ms  %s" % rows[-1])

first, later = rows[0], rows[1:]
fails = []
if first[1] != 1:
    fails.append("the first attempt did not ask the model once")
if any(r[1] for r in later):
    fails.append("a repeat still asked the model")
if any(r[2] == "abstain" for r in rows):
    fails.append("an attempt abstained")
if later and later[0][3] != "learned repair":
    fails.append("the repeat is not named as replayed")

print("decodes per attempt: %s" % [r[1] for r in rows])
print("replayed answer cost %.1f ms against %.1f ms decoded (%.1fx)" % (
    later[0][4] if later else 0, first[4],
    (first[4] / later[0][4]) if later and later[0][4] else 0))
print("LOOP-MEASURE-%s (%d failed)" % ("OK" if not fails else "FAILED",
                                       len(fails)))
for f in fails:
    print("  FAIL " + f)
sys.exit(1 if fails else 0)
