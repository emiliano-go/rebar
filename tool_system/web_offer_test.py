"""Web offer: ask before searching when auto-web is off.

Pins the defect of 16/12/2026: with auto-web off, "what is bash?" (no
matching answer in the archive) searched the web anyway, and the offer
sentence never reached the answer. The contract now:

  1. auto-web off: no lookup happens, and the answer carries the offer
     ("I can search online for it - want me to?") plus the offer
     vocabulary's web/mistake buttons;
  2. the person agrees by typing "web" (the button's send word): the
     lookup happens;
  3. auto-web on: the lookup happens directly, as before.

The lookup is faked: no network in tests.
Run: .venv/bin/python tool_system/web_offer_test.py
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

ROOT = "/tmp/rebar_suites/web_offer_test"  # isolated: never touch production
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(ROOT, exist_ok=True)

# the engine in this process: the suite fakes its lookup and flips auto-web,
# which a proxy could not carry into the server child (see engine_inproc)
import engine_inproc as tool_ctl  # noqa: E402
from api_text import ui_metadata  # noqa: E402

fails = [0]


def gate(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " :: " + str(note)[:300]))
    if not ok:
        fails[0] += 1


ctl = tool_ctl.ToolCtl(user="weboffer", data=ROOT)

calls = []


def fake_lookup(q, resort=False):
    calls.append((q, resort))
    return {"status": "done", "tool": "web", "action": "query",
            "query": q, "value": "Bash is a shell.", "source":
            "https://example.invalid/bash", "resort": resort}


ctl._web_lookup = fake_lookup

# 1. auto-web off: the offer is the answer, and nothing is searched
ctl._auto_web = False
calls.clear()
r = ctl.handle("what is bash?")
gate("auto-web off returns an offer",
     r.get("status") == "abstain" and r.get("reason") == "no_tool", r)
gate("the offer says it can search online",
     "search online" in (r.get("advice") or ""), r)
gate("no lookup happens before consent", calls == [], calls)
sends = [b.get("send") for b in ui_metadata(r, "what is bash?")
         if b.get("kind") == "button"]
gate("the offer carries the web and mistake buttons",
     "web" in sends and "mistake" in sends, sends)

# the definition lane itself (archive loaded, no definition) obeys the same
# rule: it may not search before the person agrees either
calls.clear()
d = ctl._web_definition("what is bash?", "bash")
gate("_web_definition offers instead of searching",
     d.get("status") == "abstain"
     and "search online" in (d.get("advice") or "") and calls == [],
     (d, calls))

# 2. the person agrees: "web" performs the lookup
calls.clear()
r2 = ctl.handle("web")
gate("typing web performs the lookup", bool(calls), calls)
gate("the lookup answers the refused definition",
     r2.get("status") == "done" and r2.get("tool") == "web", r2)

# 3. auto-web on: the lookup happens directly
ctl._auto_web = True
calls.clear()
r3 = ctl.handle("what is bash?")
gate("auto-web on searches directly", bool(calls), calls)
gate("auto-web on keeps the web answer",
     r3.get("status") == "done" and r3.get("tool") == "web", r3)

# 4. an explicit web lookup that finds nothing renders as a web miss, not as
# an unsupported record-tool action ("I have web, but not for that").
import render_answer as _ra  # noqa: E402
_miss = {"status": "abstain", "reason": "no_tool", "tool": "web",
         "action": "query", "detail": "no source in English for 'x'"}
_case = _ra._refusal_case(_miss)
gate("a failed web lookup is classified as web_failed",
     _case.get("kind") == "web_failed", _case)
_md = _ra._render_b23(_miss, "abstain")
gate("a failed web lookup says it searched, not 'I have web'",
     "web answer" in _md.lower() and "I have **web**" not in _md, _md)

print("WEB-OFFER-TEST-DONE fail=%d" % fails[0])
sys.exit(1 if fails[0] else 0)
