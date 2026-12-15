#!/usr/bin/env python3
"""Parity test: copy gate, hybrid gate and contract share one grounding rule."""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

WORK = tempfile.mkdtemp(prefix="rebar_grounding_parity_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DATA_ROOT"] = WORK

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import organ.contract as contract  # noqa: E402
import organ.hybrid as hybrid  # noqa: E402

shutil.copy(tool_ctl.BUNDLED, os.path.join(WORK, "registry.json"))
os.environ["REBAR_REGISTRY_FILE"] = os.path.join(WORK, "registry.json")
ctl = tool_ctl.ToolCtl(user="parity", data=WORK)


class Slot:
    kind = "text"


checks = 0
fails = 0


def check(name, cond, extra=""):
    global checks, fails
    checks += 1
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)))
    if not cond:
        fails += 1


PAIRS = [
    ("mark mlik as bought", "mark milk as bought", "milk", "mlik", True),
    ("mark mlik as bought", "mark zzzz as bought", "zzzz", "mlik", False),
    ("at 5pm", "at 5pm", "5pm", "5pm", True),
    ("at 5pm", "at 6pm", "6pm", "5pm", False),
    ("what", "waht", "waht", "what", True),
    ("remember", "rmember", "rmember", "remember", True),
]

for orig, prop, value, source, want in PAIRS:
    ctoks = [t for t in orig.lower().split()]
    gate = hybrid._gate_passes(value, Slot(), orig.lower(), ctoks)
    # compare the full-proposal copy gate with the same single-token verdict
    cp = ctl._copy_ok(orig, prop)
    check("copy/hybrid agree: %r -> %r" % (orig, prop), gate is want and cp is want,
          (gate, cp, want))
    check("contract close agrees: %r -> %r" % (orig, prop),
          contract._close(value, source) is want,
          contract._close(value, source))

check("single edit tolerance still accepts a one-slip typo",
      hybrid._gate_passes("milk", Slot(), "mark mlik", ["mark", "mlik"]))
check("digit change is refused by both predicates",
      hybrid._gate_passes("6pm", Slot(), "at 5pm", ["at", "5pm"]) is False
      and contract._close("6pm", "5pm") is False)

print("\n%d checks, %d failed" % (checks, fails))
sys.exit(1 if fails else 0)
