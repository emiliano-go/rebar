"""Slot-fill regression tests.

Four measured traps of the args-wall fill in tool_ctl._slot_fill:
1. Inert ckpt: REBAR_SLOT=1 with a missing REBAR_SLOT_CKPT silently
   disables the fill (available() checks existence). Must equal
   slot-off: no crash, fields untouched. (A gate run once attributed
   a regression to a filter change when in fact the tagger never
   loaded.)
2. Anchor-proximity binding: a missing number@ field binds the span
   following its anchor word, independent of the span list order.
3. The 'not fields' gate: a call where nothing parsed deterministically
   is never completed by the tagger (wrong-route protection).
4. Comma guard: a string span containing a comma never fills value@.

No torch needed: the tagger is monkeypatched. Run: python3 slot_fill_test.py
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
# Direct register_tool calls use the shared registry; strict MCP keeps that
# process-wide method off unless the deployment opts in.
os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")
os.environ["REBAR_SLOT"] = "1"
os.environ["REBAR_SLOT_CKPT"] = "/nonexistent/slot.pt"

ROOT = "/tmp/rebar_suites/slot_fill_test"  # isolated: never touch production
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users", "default"), exist_ok=True)

# Registry isolation: register_tool persists into the registry the PACKAGE read
# at import time, not the one ToolCtl is built with. Setting this after the
# import absorbed a test spec into the SHIPPED tools_registry.json twice: once
# when a gate run routed irrelevance probes to the leaked tool, and again on
# 08/12/26, when a tool with no capability declaration sat in the shipped file
# and broke test_capabilities and test_all_tools in rebar-mcp. The path is
# therefore set before rebartools is imported.
REG = os.path.join(ROOT, "registry.json")
with open(REG, "w") as fh:
    json.dump({"tools": []}, fh)
os.environ["REBAR_REGISTRY_FILE"] = REG

# The engine runs in this process: the binding gates below monkeypatch the
# slot tagger, and through the MCP proxy those patches stayed in the test
# process while the server child kept the shipped tagger (the same trap
# trace_test hit). engine_inproc opens the engine directly.
import engine_inproc as tool_ctl  # noqa: E402
import slot_extractor  # noqa: E402

SPEC = {
    "name": "triangle_probe",
    "keywords": ["triangle_probe", "triangle", "area"],
    "strong_keywords": ["triangle_probe", "triangle"],
    "verbs": {"create": ["calculate"]},
    "archive": "triangle_probe.json",
    "actions": ["create"],
    "fields": {"base": "number@base", "height": "number@height",
               "unit": "value@unit"},
    "id_prefix": "tp",
    "nouns": {"specific": ["triangle"], "generic": []},
}

ctl = tool_ctl.ToolCtl(data=ROOT)
ctl.register_tool(SPEC)
assert "triangle_probe" in ctl.tools, "spec registration failed"

fail = 0


def chk(name, cond):
    global fail
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fail += 1


# --- trap 1: missing ckpt is inert (real slot_extractor, no patch) ------
f = {"unit": "meters"}
ctl._slot_fill("triangle_probe", "calculate base 10 height 5", f)
chk("missing ckpt: inert, fields untouched, no crash",
    f == {"unit": "meters"})

# --- monkeypatch the tagger for the binding tests -----------------------
slot_extractor.available = lambda: True


def spans_of(text, specs):
    """[(start, end, kind, value)] with byte offsets, in the GIVEN order."""
    b = text.encode("utf-8")

    def off(s):
        return b.find(s.encode("utf-8"))

    out = []
    for s, kind in specs:
        i = off(s)
        out.append((i, i + len(s.encode("utf-8")), kind, s))
    return out


TEXT_A = "calculate the triangle area: the base is 10 and the height is 5"
slot_extractor.decode = lambda t: spans_of(
    t, [("5", "num"), ("10", "num")]) if t == TEXT_A else []

# trap 2: anchor proximity beats span list order (order-zip would
# give base=5, height=10)
f = {"unit": "meters"}
ctl._slot_fill("triangle_probe", TEXT_A, f)
chk("anchor proximity: base binds 10, height binds 5 (list order reversed)",
    f.get("base") == 10 and f.get("height") == 5)

# --- fallback: no anchors in text -> declaration-order zip --------------
TEXT_B = "calculate the triangle area for 10 and then 5"
slot_extractor.decode = lambda t: spans_of(
    t, [("10", "num"), ("5", "num")]) if t == TEXT_B else []
f = {"unit": "meters"}
ctl._slot_fill("triangle_probe", TEXT_B, f)
chk("no anchors: order fallback fills base=10, height=5",
    f.get("base") == 10 and f.get("height") == 5)

# --- trap 3: the 'not fields' gate --------------------------------------
TEXT_C = "calculate 10 and 5"
slot_extractor.decode = lambda t: spans_of(
    t, [("10", "num"), ("5", "num")]) if t == TEXT_C else []
f = {}
ctl._slot_fill("triangle_probe", TEXT_C, f)
chk("nothing parsed deterministically: tagger never completes the call",
    f == {})

# --- trap 4: comma guard on value@ spans --------------------------------
TEXT_D = "calculate the triangle area base 10 unit meters, cheese"
slot_extractor.decode = lambda t: spans_of(
    t, [("10", "num"), ("meters, cheese", "str")]) if t == TEXT_D else []
f = {"base": 10}
ctl._slot_fill("triangle_probe", TEXT_D, f)
chk("comma inside a string span never fills value@",
    "unit" not in f and f.get("base") == 10)

print("SLOT-FILL-%s fail=%d" % ("DONE" if fail == 0 else "FAIL", fail))
sys.exit(1 if fail else 0)
