"""A fact the owner dates began when they said it did, not when they said it.

"I have lived in Montevideo since 2019" is not a fact about this afternoon. It
was true in 2019 and it is true now, and the store keeps a window for exactly
that question. Every fact taught carried the window's start from the moment it
was taught, so asking what was believed in 2020 answered "nothing was believed
about that" about a sentence that said 2019 in it.

Two things follow from reading the date. The date is the window and not the
value: kept in both, the value reads back as "montevideo since 2019", which is a
fact whose wording changes every time it is said and which states the same thing
twice. And the date is said back, because a reply that takes the person's words
for a date and then drops them reads as an engine that did not listen.

The store is a temporary project and the facts are probe values, so nothing here
touches the owner's memory.
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DATA = tempfile.mkdtemp(prefix="fact_dated_data_")
STORE = tempfile.mkdtemp(prefix="fact_dated_store_")
os.environ["REBAR_TOTEM"] = "1"
os.environ["REBAR_TOTEM_PROJECT"] = STORE

import rebar_api  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:200]))
    if not cond:
        fails += 1


ctl = tool_ctl.ToolCtl(user="probe", data=DATA)
rebar_api.ctl = lambda: ctl
client = ctl._totem()


def taught(sentence):
    got = ctl.handle(sentence)
    if got.get("status") == "pending_confirm":
        # re-teaching is supervised: the reply asks before it changes what a
        # person already said, and this goes through that gate rather than round
        got = ctl.handle("confirm")
    return got


def record(title):
    return next((r for r in ctl._read("facts")
                 if str(r.get("title", "")).lower() == title), None)


def mirrored(title):
    return next((i for i in (client.memory_search(
        query=title, tags=["rebar"], limit=20) or [])
        if title in str(i.get("title", "")).lower()), None)


# 1. a day the sentence gives becomes the day the fact began
taught("remember that my home town is montevideo since 2019")
home = record("home town") or {}
gate("a sentence that says when a fact began carries that day",
     str(home.get("stated_since") or "").startswith("2019-01-01"),
     home.get("stated_since"))

# 2. the date is the window, not the wording: the value is the fact
gate("the value is the fact and not the date",
     str(home.get("value", "")).strip().lower() == "montevideo",
     home.get("value"))

# 3. the store's window starts where they said it did
item = mirrored("home town") or {}
gate("the store dates the memory from the year they gave",
     str(item.get("validFrom") or "").startswith("2019-01-01"),
     item.get("validFrom"))

# 4. and a question about that time reaches it
doc = rebar_api._recall("what is my home town", as_of="2020-06-01")
gate("a question about 2020 reaches a fact that began in 2019",
     bool(doc.get("items")), [i.get("title") for i in doc.get("items") or []])

# 5. while a question about before it does not, and says why
doc = rebar_api._recall("what is my home town", as_of="2018-06-01")
gate("a question about 2018 does not reach it, and says so",
     not doc.get("items") and bool(doc.get("note")),
     doc.get("note"))

# 6. a month they named is kept as the month
taught("remember that my gym is on main street since march 2015")
gym = record("gym") or {}
gate("a month they named is kept",
     str(gym.get("stated_since") or "").startswith("2015-03-01"),
     gym.get("stated_since"))

# 7. a year that is the value is not a date: no cue word, no window
taught("remember that my gate number is 2019")
gate("a year with no cue word is the value, not a date",
     record("gate number") is not None
     and not (record("gate number") or {}).get("stated_since"),
     (record("gate number") or {}).get("stated_since"))

# 8. when it was written is still its own field, separate from when it began
gate("the day it was written is kept apart from the day it began",
     bool(home.get("valid_from"))
     and not str(home.get("valid_from")).startswith("2019"),
     (home.get("valid_from"), home.get("stated_since")))

# 9. the reply says the date back rather than spending it
spoken = rebar_api.render(ctl.handle("what is my home town"))
gate("the answer says the day back",
     "since 2019" in spoken, spoken[:120])

print("\nGATES: %d failed" % fails)
print("DONE")
sys.exit(1 if fails else 0)
