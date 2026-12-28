"""Refusal quality: a refusal is context aware, human, and still offers an exit.

Three cases, told apart by what the engine resolved:
  (i)   the product does not do this at all     -> say so, offer the web
  (ii)  unknown subject, nothing to look up     -> say that plainly, ask to rephrase
  (iii) known subject, unsupported action       -> name what IS supported

Also pins: no developer reason words in customer text (they stay in the
trace), a different next step per case, and the offer contract - the typed
words "web" and "mistake" from core_py/offer_vocabulary.json still dispatch.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("REBAR_DATA_ROOT",
                      tempfile.mkdtemp(prefix="refusal-quality-", dir="/var/tmp"))
os.environ.setdefault("REBAR_DECODER", "0")

# the engine in this process: the suite stubs the web lookup, which the
# MCP proxy cannot carry into the server child
import engine_inproc as tool_ctl  # noqa: E402
from rebar_api import render  # noqa: E402

fails = []


def gate(name, ok, got):
    if not ok:
        fails.append(name)
        print("FAIL %s\n  got: %r" % (name, got))
    else:
        print("ok   %s" % name)


# the offer is what a person who turned search off sees
os.environ["REBAR_AUTO_WEB"] = "0"
ctl = tool_ctl.ToolCtl()

# ---- (i) not something this product does at all -------------------------
r_i = ctl.handle("who won the world cup in 2022")
a_i = render(r_i)
gate("i: refused", r_i.get("status") == "abstain", r_i)
gate("i: says it is not something I do",
     "isn't something I do" in a_i, a_i)
gate("i: next step offers the web lookup", a_i.rstrip().endswith(
    "If you want it looked up online, say **web** and I'll search for it."), a_i)
gate("i: no invented feature talk", "out of my scope" not in a_i, a_i)

# ---- (ii) unknown subject, nothing to look up ---------------------------
r_ii = ctl.handle("olive coil")
a_ii = render(r_ii)
gate("ii: refused", r_ii.get("status") == "abstain", r_ii)
gate("ii: says the subject is unknown, nothing matches",
     "don't know what 'olive coil' refers to" in a_ii
     and "nothing on file matches it" in a_ii, a_ii)
gate("ii: next step is a rephrase, not a web offer",
     a_ii.rstrip().endswith(
         "Rephrase it - name the record you mean, or say what you want me "
         "to do with it.") and "**web**" not in a_ii, a_ii)

r_ii2 = ctl.handle("what is my dentist's address")
a_ii2 = render(r_ii2)
gate("ii: missing record refused", r_ii2.get("status") == "abstain", r_ii2)
gate("ii: missing record says nothing is on record",
     "don't have that on record" in a_ii2, a_ii2)
gate("ii: missing record next step names the record or an add",
     "Tell me the name it's filed under" in a_ii2
     and "'add a meeting'" in a_ii2, a_ii2)

# ---- (iii) known subject, unsupported action ----------------------------
r_iii = ctl.handle("refinance my expenses")
a_iii = render(r_iii)
gate("iii: refused", r_iii.get("status") == "abstain", r_iii)
gate("iii: names the subject it did recognise",
     "I know **expenses**" in a_iii, a_iii)
gate("iii: says what is supported",
     "add" in a_iii and "list or total" in a_iii and "remove" in a_iii, a_iii)
gate("iii: next step names a supported verb",
     a_iii.rstrip().endswith(
         "Name one of those verbs - for example 'add an expense' - and "
         "I'll do it."), a_iii)
gate("iii: never prints the internal reason", "no_action" not in a_iii, a_iii)

# ---- no internal reason words in customer text -------------------------
INTERNAL = ("contract:", "no compatible", "no_tool", "no_action",
            "family_rejected", "fallback", "doorman", "intent decoder",
            "verdict", "reason:")
for name, out in (("i", a_i), ("ii", a_ii), ("ii-record", a_ii2),
                  ("iii", a_iii)):
    bad = [w for w in INTERNAL if w in out.lower()]
    gate("%s: no internal reason words" % name, not bad, (bad, out))

# a raw internal detail must be dropped from customer text, not echoed
raw = render({"status": "abstain", "reason": "no_tool",
              "detail": "contract: no compatible command"})
gate("internal detail is suppressed",
     "contract:" not in raw and "no compatible" not in raw, raw)

# ---- the offer contract: typed words still dispatch ---------------------
calls = []
ctl._web_lookup = lambda *a, **k: (calls.append(a) or
                                  {"status": "done", "tool": "web",
                                   "value": "stub"})
ctl.handle("olive coil")
r_web = ctl.handle("web")
gate("web dispatches after a refusal",
     r_web.get("status") == "done" and r_web.get("tool") == "web"
     and calls, r_web)
r_mistake = ctl.handle("mistake")
gate("mistake dispatches as a rephrase ask",
     r_mistake.get("status") == "smalltalk"
     and "try again" in (r_mistake.get("reply") or ""), r_mistake)

# ---- a definition that fell through routing still offers the lookup -----
# The definition lane can only offer after the ordinary pipeline has run
# (web_only); without that call site the offer existed in the function and
# never reached the answer, so this gate is the call site's contract.
calls.clear()
ctl._auto_web = False
r_def = ctl.handle("what is a quokka")
gate("a definition refusal carries the web offer",
     r_def.get("status") == "abstain"
     and "search online" in (r_def.get("advice") or ""), r_def)
gate("the offer does not search before consent", not calls, calls)

print("\n%d unexpected" % len(fails))
sys.exit(1 if fails else 0)
