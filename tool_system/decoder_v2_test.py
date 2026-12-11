"""Decoder v2 serving path (fallback): env-gated schema-rendered prompt.

With REBAR_DECODER_V2 unset the fallback calls decode() exactly as
before. With it set, the prompt carries the routed tool's spec plus
dense-route siblings (rendered by organ.render) and a facts line,
and decode_prompt is used. Stubs record which path ran and what
prompt was built; the stub proposal flows through the copy gate and
replay like any other repair.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "1"

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import intent_decoder  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:150]))
    if not cond:
        fails += 1


ROOT = tempfile.mkdtemp(prefix="decv2_")
REG = os.path.join(ROOT, "registry.json")
shutil.copy(tool_ctl.BUNDLED, REG)
os.environ["REBAR_REGISTRY_FILE"] = REG

calls = []
intent_decoder.available = lambda: True
intent_decoder.last_confidence = lambda: 0.99


def fake_decode(t, **_kw):
    calls.append(("decode", t))
    return "add milk to my shopping list"


def fake_decode_prompt(prompt_ids, **_kw):
    calls.append(("decode_prompt", bytes(
        b for b in prompt_ids if b < 256).decode("utf-8", "replace")))
    return "add milk to my shopping list"


intent_decoder.decode = fake_decode
intent_decoder.decode_prompt = fake_decode_prompt

ctl = tool_ctl.ToolCtl(user="default", data=os.path.join(ROOT, "data"))

os.environ.pop("REBAR_DECODER_V2", None)
calls.clear()
r = ctl.handle("add mlik to my shopping list")
gate("v2 off: plain decode() path",
     calls and calls[0][0] == "decode", calls[:1])
gate("v2 off: repair still lands", r.get("status") in ("done", "pending_confirm"),
     r.get("status"))

os.environ["REBAR_DECODER_V2"] = "1"
calls.clear()
# fresh instance so any cached repair lesson from the v1 pass cannot answer
ctl2 = tool_ctl.ToolCtl(user="default",
                        data=tempfile.mkdtemp(prefix="decv2b_"))
r = ctl2.handle("add mlik to my shopping list")
gate("v2 on: decode_prompt path taken",
     calls and calls[0][0] == "decode_prompt", calls[:1])
prompt_text = calls[0][1] if calls else ""
gate("v2 prompt carries rendered specs",
     "@shopping(" in prompt_text, prompt_text[:120])
gate("v2 prompt carries the facts line",
     "date: 2026-" in prompt_text, prompt_text[:60])
gate("v2 prompt carries the query", "mlik" in prompt_text, prompt_text[-60:])
gate("v2 repair lands through copy gate + replay",
     r.get("status") in ("done", "pending_confirm"), r.get("status"))

print("DECODER-V2-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
