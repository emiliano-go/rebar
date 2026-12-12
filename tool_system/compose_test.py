"""Hierarchical compose (organ/compose.py over the Rust core in
fastpath-rs): assembly order, conclusion lift, merge grounding +
fallback. Stubs stand in for the model generator: gen_ok echoes
Passage B with a lowercase connective (grounded), gen_bad invents
numbers (rejected), gen_boom raises (degrades to juxtaposition).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

from organ.compose import compose_sections

fails = 0


def check(msg, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + msg + (("  " + str(detail)) if not ok else ""))
    if not ok:
        fails += 1


SECTIONS = [
    ("Alpha", ["Alpha began in 2010 with three staff. "
               "It grew steadily through the decade."]),
    ("Beta", ["Beta expanded into Europe in 2015. "
              "Its network now spans nine countries."]),
]


def gen_ok(prompt):
    b = prompt.split("Passage B: ", 1)[1].split("\nTransition:", 1)[0]
    return "and then " + b


def gen_bad(prompt):
    return "In 1997, revenue reached 42 million dollars."


def gen_boom(prompt):
    raise RuntimeError("model down")


doc = compose_sections(SECTIONS, generate=gen_ok)
parts = doc.split("\n\n")
check("title first", parts[0] == "Alpha", parts[:2])
check("leaf drops its last sentence (lifted as conclusion)",
      "Alpha began in 2010 with three staff." in parts
      and "It grew steadily through the decade." not in parts[1], parts)
check("conclusion stands alone",
      "It grew steadily through the decade." in parts, parts)
check("merge paragraph present and grounded",
      any(p.startswith("and then") for p in parts), parts)
check("second topic follows merge",
      "Beta" in parts
      and any(p.startswith("and then") for p in parts[:parts.index("Beta")]),
      parts)
check("verbatim spans preserved",
      "Beta expanded into Europe in 2015." in doc
      and "Its network now spans nine countries." in doc, doc)

doc_bad = compose_sections(SECTIONS, generate=gen_bad)
check("ungrounded merge rejected (juxtaposition)",
      "1997" not in doc_bad and "Beta" in doc_bad.split("\n\n"), doc_bad)

doc_boom = compose_sections(SECTIONS, generate=gen_boom)
check("generator failure degrades, never crashes",
      "Alpha" in doc_boom and "Beta" in doc_boom, doc_boom[:120])

doc_none = compose_sections(SECTIONS, generate=lambda p: None)
check("no generator: extractive document still assembled",
      doc_none.startswith("Alpha") and "Beta expanded into Europe" in doc_none,
      doc_none[:120])

single = compose_sections(SECTIONS[:1], generate=gen_ok)
check("single topic: no merge needed",
      "and then" not in single and single.startswith("Alpha"), single[:120])

check("empty sections -> empty document",
      compose_sections([], generate=gen_ok) == ""
      and compose_sections([("X", [])], generate=gen_ok) == "")

print("\n%d fail(s)" % fails)
sys.exit(1 if fails else 0)
