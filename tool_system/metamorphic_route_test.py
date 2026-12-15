"""Metamorphic relations over routing (LLMorph-style, arXiv:2511.02108).

No gold labels needed: transform a command while preserving meaning and
require the routed tool to be unchanged. Relations exercised:
  R1 case/whitespace/punctuation invariance
  R2 conjunction-clause order swap (shopping lists)
  R3 paraphrase pairs from the production phrasings
  R4 misspelling-slip invariance (route must not change on a typo that
     the slip path is designed to absorb)
A violation is a routing fault regardless of which tool is "right".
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


from rebartools.tool_ctl import ToolCtl  # noqa: E402

ctl = ToolCtl(user="metamorphic", data=tempfile.mkdtemp(prefix="meta_"))


def route_tool(text):
    ranked = ctl.route(text) or []
    return ranked[0][0] if ranked else None


# R1: surface invariance
for base in ("add milk to my shopping list",
             "what is my wifi password",
             "remove eggs from my shopping list"):
    a = route_tool(base)
    b = route_tool("  " + base.upper() + ".  ")
    gate("R1 case/ws/punct invariance: %s..." % base[:24],
         a == b and a is not None, (a, b))

# R2: clause order swap
x = route_tool("add milk and eggs to my shopping list")
y = route_tool("add eggs and milk to my shopping list")
gate("R2 conjunction order invariance", x == y and x is not None, (x, y))

# R3: paraphrase pairs (production phrasings)
pairs = [
    ("add milk to my shopping list", "put milk on my shopping list"),
    ("remove insulin from my meds", "take insulin off the meds list"),
    ("what is my wifi password", "tell me the wifi password"),
]
for a_text, b_text in pairs:
    a, b = route_tool(a_text), route_tool(b_text)
    gate("R3 paraphrase: %s..." % a_text[:24], a == b and a is not None, (a, b))

# R4: slip invariance -- one-edit typos on distinctive words
for base, typo in (("add milk to my shopping list", "add milf to my shopping list"),
                   ("what is my wifi password", "what is my wifi passwrod")):
    a, b = route_tool(base), route_tool(typo)
    gate("R4 slip invariance: %s" % typo[:24], a == b and a is not None, (a, b))

# R5: routing is deterministic -- same input twice, same answer
t = "add oat milk to my shopping list"
gate("R5 determinism", route_tool(t) == route_tool(t))

print("FAILURES: %d" % len(FAILS) if FAILS else "METAMORPHIC-OK")
sys.exit(1 if FAILS else 0)
