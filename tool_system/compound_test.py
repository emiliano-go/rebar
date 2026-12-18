#!/usr/bin/env python3
"""Two requests in one sentence are two requests, not one chimera.

"schedule a meeting with isla on friday at 3pm and another with ravi on monday
at 10am" used to store isla on monday at 3pm: the name and the time from the
first half, the date from the second, and ravi and 10am nowhere. That is a
meeting nobody asked for, written silently, which is the one failure a personal
assistant cannot have - worse than refusing, because the store now disagrees with
the person about their own week.

What decides a split is the registry, not the word "and". Both halves must reach
the same tool, and the second must start with a verb that tool declares in its
own phrasing template. So "add milk and eggs to my shopping list" stays one
request with two items, "schedule a meeting with Nina and Leo" stays one record
with two people, and "when is my meeting with Nina and Leo" stays one question.

Run with the sibling checkout importable:
    PYTHONPATH=/path/to/rebar-mcp python3 compound_test.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SIBLING = os.path.abspath(os.path.join(HERE, "..", "..", "rebar-mcp"))
if SIBLING not in sys.path:
    sys.path.insert(0, SIBLING)
try:
    from rebartools.tool_ctl import ToolCtl
except Exception as exc:  # pragma: no cover - the sweep reports the skip
    print("compound: cannot import the organ (%s)" % exc)
    print("COMPOUND-SKIP")
    sys.exit(0)

FAILS = []


def check(name, cond, detail=""):
    print("  %-58s %s %s" % (name, "ok" if cond else "FAIL",
                             (str(detail)[:120] if not cond else "")))
    if not cond:
        FAILS.append(name)


ROOT = tempfile.mkdtemp(prefix="compound-")
CTL = ToolCtl(user="default", data=ROOT)


def stored(name):
    return CTL._load(name)


print("compound: one sentence, two requests")

# 1. the sentence that started this: two meetings, and neither one invented
before = len(stored("meetings"))
r = CTL.handle("schedule a meeting with isla on friday at 3pm and another "
               "with ravi on monday at 10am")
written = stored("meetings")[before:]
print("  stored:", [(m.get("who"), m.get("date"), m.get("time"))
                    for m in written])
check("two requests in one sentence are two parts",
      len(r.get("parts") or []) == 2, r.get("note"))
check("the turn says it served both",
      (r.get("note") or "").endswith("2 served"), r.get("note"))
check("both meetings are stored", len(written) == 2, written)
check("the second half keeps its own person",
      sorted((m.get("who") or "") for m in written) == ["isla", "ravi"],
      written)
check("and its own time",
      sorted((m.get("time") or "") for m in written) == ["10:00", "15:00"],
      written)
check("no record mixes the two halves", not any(
    (m.get("who") == "isla" and m.get("time") == "10:00")
    or (m.get("who") == "ravi" and m.get("time") == "15:00")
    for m in written), written)
check("and the first half keeps its own date", any(
    m.get("who") == "isla" and m.get("time") == "15:00" for m in written),
    written)

# 2. a list inside one request is not a second request
before = len(stored("shopping"))
r = CTL.handle("add milk and eggs to my shopping list")
check("a list inside one request stays one request",
      not r.get("parts"), r.get("note"))
check("but each named item is its own record",
      sorted((row.get("item") or "") for row in stored("shopping")[before:])
      == ["eggs", "milk"], stored("shopping")[before:])

# 3. two explicit requests are two, and both land. The items are ones this
#    store already holds: a new item answers "not on your list yet - confirm"
#    by design, which is a property of the shopping tool and nothing to do with
#    how a sentence splits.
before = len(stored("shopping"))
r = CTL.handle("add bread to my shopping list and add apples to my shopping "
               "list")
check("two explicit requests are two parts",
      len(r.get("parts") or []) == 2, r.get("note"))
check("and both items land",
      sorted((row.get("item") or "") for row in stored("shopping")[before:])
      == ["apples", "bread"], stored("shopping")[before:])

# 4. a joint record is one request, not two: the "and" joins people
r = CTL.handle("schedule a meeting with Nina and Leo")
check("two people in one meeting is one request",
      not r.get("parts"), r.get("note"))

# 5. a question about two people is one question
r = CTL.handle("when is my meeting with Nina and Leo")
check("a question is never split, whatever it contains",
      not r.get("parts"), r.get("note"))

# 6. a second half that is not a request of the same kind is left alone
before = len(stored("meetings"))
r = CTL.handle("schedule a meeting with isla on friday at 9am and the sky is "
               "blue")
check("a half that is not a request does not split",
      not r.get("parts"), r.get("note"))
check("and the one request it contains is still served",
      len(stored("meetings")) == before + 1,
      len(stored("meetings")) - before)

# 7. two intents with a delete compose into a plan: the delete waits at the
# gate and the meeting is NOT written until confirm (the script's P22 rule)
CTL.handle("add honey to my shopping list")
check("a declared noun alone still names its tool",
      CTL.route("remove the honey") == "shopping",
      CTL.route("remove the honey"))
meetings_before = len(stored("meetings"))
r = CTL.handle("remove honey from my shopping list and schedule a meeting "
               "with Leo on monday at 10am")
check("the first half still waits for a decision",
      (CTL.pending or {}).get("action") == "delete"
      and (CTL.pending or {}).get("tool") == "shopping",
      CTL.pending)
check("and the second half is not written before the decision",
      len(stored("meetings")) == meetings_before,
      stored("meetings")[meetings_before:])
r = CTL.handle("confirm")
check("and the next turn runs both plan steps",
      r.get("status") == "done" and r.get("action") == "complete", r)
check("the item is gone",
      not any(row.get("item") == "honey" for row in stored("shopping")),
      stored("shopping"))
check("and the meeting landed on confirm",
      len(stored("meetings")) == meetings_before + 1,
      stored("meetings")[meetings_before:])

# 8. a comma before an explicit verb is a second request, not an argument of
#    the first. "add milk, remove eggs" used to be read as one delete and
#    removed the milk; the eggs were never on file and never mentioned again.
r = CTL.handle("add milk, remove unicorn")
check("a comma before a verb is handled as two requests",
      bool(r.get("parts")), r.get("note"))
check("and the remove verb does not retarget the item before the comma",
      not (CTL.pending
           and (CTL.pending.get("record") or {}).get("item") == "milk"),
      CTL.pending)
check("the item before the comma is still stored",
      any(row.get("item") == "milk" for row in stored("shopping")),
      stored("shopping"))

# 9. a semicolon between two complete commands is two requests; a semicolon
#    inside prose is still punctuation
before = len(stored("shopping"))
r = CTL.handle("add bread to my shopping list; add apples to my shopping list")
check("a semicolon between two commands is two parts",
      len(r.get("parts") or []) == 2, r.get("note"))
check("and both items are on the list",
      {"bread", "apples"} <= {row.get("item")
                              for row in stored("shopping")},
      stored("shopping"))
r = CTL.handle("add a note: alpha; beta")
check("a semicolon in a note body is not a split",
      not r.get("parts"), r.get("note"))

shutil.rmtree(ROOT, ignore_errors=True)
print("COMPOUND-%s: %d gate(s) failed"
      % ("OK" if not FAILS else "FAIL", len(FAILS)))
sys.exit(1 if FAILS else 0)
