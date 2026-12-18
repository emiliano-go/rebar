#!/usr/bin/env python3
"""Regressions the 2026-12-18 benchmark rerun found in the tool layer.

Each check is one sentence that used to be answered correctly and was not:
a fronted destination split off as its own request, a slipped delete verb
refused after the store and the row were both identified, a copula kept
inside a record's label, and a word amount lost when the currency field
claimed the currency word first.

Run with the sibling checkout importable:
    PYTHONPATH=/path/to/rebar-mcp python3 tool_layer_regression_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SIBLING = os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp"))
if SIBLING not in sys.path:
    sys.path.insert(0, SIBLING)
try:
    from rebartools.tool_ctl import ToolCtl
    from core_py import sqlite_store
except Exception as exc:  # pragma: no cover - the sweep reports the skip
    print("tool-layer: cannot import the organ (%s)" % exc)
    print("TOOL-LAYER-SKIP")
    sys.exit(0)

FAILS = []


def check(name, cond, detail=""):
    print("  %-58s %s %s" % (name, "ok" if cond else "FAIL",
                             (str(detail)[:160] if not cond else "")))
    if not cond:
        FAILS.append(name)


ROOT = tempfile.mkdtemp(prefix="tool-layer-")
CTL = ToolCtl(user="default", data=ROOT)

# 1. a fronted destination modifies the request, it is not a request.
#    "to my shopping list, add milk" was split at the comma because the
#    destination routes to shopping; the first half then abstained with
#    no_subject and the turn was a partial with no action.
r = CTL.handle("to my shopping list, add milk")
check("a fronted destination is one request",
      r.get("status") == "done" and not r.get("parts"),
      (r.get("status"), r.get("parts")))
check("and the request it modifies still writes",
      ((r.get("record") or {}).get("item") or "") == "milk",
      r.get("record"))

# 2. a delete verb one slip from a real one, in the "W X from Y" shape, is a
#    delete: it goes through the confirm gate instead of being refused.
sqlite_store.save_records(CTL.data, "shopping", [
    {"id": "s1", "item": "bread", "qty": 1, "bought": False}])
r = CTL.handle("reemove bread from my shopping list")
check("a slipped delete verb is still a delete",
      r.get("status") == "pending_confirm" and r.get("action") == "delete",
      (r.get("status"), r.get("action"), r.get("reason")))
CTL.handle("decline")

# 3. the copula ends a label: "25 dollars on lunch is what i spent" names
#    lunch, not "lunch is".
r = CTL.handle("25 dollars on lunch is what i spent")
check("a copula does not leak into the label",
      ((r.get("record") or {}).get("item") or "") == "lunch",
      r.get("record"))

# 4. a word amount is still an amount after the currency field reads the
#    currency word: "twenty five dollars" lost its figure and the turn
#    abstained with no_value.
r = CTL.handle("i spent twenty five dollars on lunch")
check("a word amount survives the currency field",
      (r.get("record") or {}).get("amount") == 25,
      (r.get("status"), r.get("record"), r.get("reason")))


# --- held-out variants ------------------------------------------------------
# The cases above are the sentences the rerun found. These are other words,
# tools and slips over the same rules: a fix that memorised the original
# sentence does not pass here.
sqlite_store.save_records(CTL.data, "books", [{"id": "b1", "title": "dune"}])


def field_of(result, field):
    rec = result.get("record") or result.get("changes") or {}
    return rec.get(field)


HELD = [
    ("to my reading list, add foundation", "books", "create", "title",
     "foundation"),
    ("on my shopping list, add butter", "shopping", "create", "item",
     "butter"),
    ("with Ana at 2pm on Friday, schedule a meeting", "meetings", "create",
     "who", "Ana"),
    ("12 dollars on tea is what i paid", "expenses", "create", "item",
     "tea"),
    ("i spent thirty two dollars on bus", "expenses", "create", "amount",
     32),
    ("i spent twelve euros on coffee", "expenses", "create", "currency",
     "EUR"),
    ("remvoe bread from my shopping list", "shopping", "delete", "item",
     "bread"),
    ("jot down jam to my shopping list", "shopping", "create", "item",
     "jam"),
]
for text, tool, action, field, want in HELD:
    r = CTL.handle(text)
    got = field_of(r, field)
    same = (str(got).lower() == str(want).lower()
            or (isinstance(got, (int, float)) and isinstance(want, (int, float))
                and float(got) == float(want)))
    check("held-out: %s" % text,
          r.get("tool") == tool and r.get("action") == action and same,
          (r.get("tool"), r.get("action"), field, got))
    if r.get("status") == "pending_confirm":
        CTL.handle("decline")

# surface perturbations of the same request: casing, politeness, spacing,
# punctuation. The rule is about the phrase, not its typography.
for text in ("TO MY SHOPPING LIST, ADD MILK",
             "to my shopping list, please add milk",
             "  to my shopping list ,  add milk  ",
             "To my shopping list, add milk."):
    r = CTL.handle(text)
    check("held-out surface: %r" % text,
          r.get("status") == "done"
          and ((r.get("record") or {}).get("item") == "milk"),
          r.get("record"))

print("TOOL-LAYER-%s: %d gate(s) failed"
      % ("OK" if not FAILS else "FAIL", len(FAILS)))
sys.exit(0 if not FAILS else 1)
