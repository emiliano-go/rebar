"""Unicode/byte-offset safety through the Rust binder (rb_bind_arguments).

History: split_clauses indexed bytes as chars and panicked on multibyte
input (fixed 93203c4). The binder works on UTF-8 bytes and returns values
that must be exact substrings of the user text at char boundaries --
a value sliced mid-codepoint is corruption, and a panic is a crash.
Each case asserts: no crash (IR or clean None), and every bound value is
a verbatim substring of the input text.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


import mcp_client as mc  # noqa: E402
from rebartools.tool_ctl import ToolCtl  # noqa: E402

ctl = ToolCtl(user="unicode-span", data=tempfile.mkdtemp(prefix="uni_"))

SPEC = {"name": "send_message", "description": "Send a message",
        "parameters": {"type": "object", "properties": {
            "to": {"type": "string", "description": "Recipient contact name"},
            "body": {"type": "string", "description": "Message body text"}},
            "required": ["to", "body"]}}


def check(name, text):
    try:
        ir = mc.bind_arguments(ctl, text, SPEC)
    except Exception as e:  # a raise here is the failure being guarded
        gate(name, False, "raised %r" % (e,))
        return
    if ir is None:
        gate(name, True, "clean None (fallback path)")
        return
    vals = [a.get("value") for a in (ir.get("arguments") or {}).values()]
    ok = all(isinstance(v, str) and v in text for v in vals if v is not None)
    gate(name, ok, vals)


check("accented recipient + body",
      "send a message to Renée saying the café closes early")
check("CJK recipient + body",
      "send a message to 田中 saying 会议改到三点")
check("emoji in body",
      "send a message to Marco saying lunch 🍕 at noon ☕ please")
check("combining marks",
      "send a message to Ana saying the file is cafe\u0301 ready")
check("RTL text",
      "send a message to Layla saying الاجتماع الساعة الثالثة")
check("mixed scripts one line",
      "send a message to Zoë saying naïve façade — déjà vu, 北京见")
check("astral-plane boundary chars",
      "send a message to Bo saying 𝄞 music and 𐍈 done")

print("FAILURES: %d" % len(FAILS) if FAILS else "UNICODE-SPAN-OK")
sys.exit(1 if FAILS else 0)
