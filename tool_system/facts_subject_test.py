"""A lesson about someone other than its owner keeps that person's name.

The claim is not that a sentence is parsed. It is that a fact whose subject is a
name the registry has never heard of becomes a record under that name, that it
can then be asked about, and that nothing else about how facts are named moved:
the owner's own phrasings keep their topics, a question still creates nothing,
and the value's words never become the record's name.
"""
import os
import sys
import tempfile

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar-mcp")

DATA = tempfile.mkdtemp(prefix="facts_subject_")
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_TOOL_DATA"] = DATA

import rebartools.tool_ctl as tool_ctl  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:160]))
    if not cond:
        fails += 1


ctl = tool_ctl.ToolCtl(user="probe", data=DATA)


def teach(text):
    return ctl.handle(text)


# ---- a third party becomes a record named after them ----
res = teach("remember that ana is a crane operator at the docks")
rec = res.get("record") or {}
gate("a lesson about a named person is kept",
     res.get("status") == "done" and res.get("action") == "create",
     res.get("status"))
gate("the record is named after the person", rec.get("title") == "ana",
     rec.get("title"))
gate("the fact is the part after the verb",
     "crane operator" in str(rec.get("value")), rec.get("value"))
gate("the value's words did not become the name",
     rec.get("title") != "operator", rec.get("title"))

# ---- and it can be asked about ----
q = teach("what is my ana?")
titles = [r.get("title") for r in (q.get("records") or [])]
gate("the record answers a question about that person",
     q.get("status") == "done" and "ana" in titles, titles)

# ---- a named relation keeps its ordinary topic ----
res = teach("remember that my friend ana is a crane operator")
rec = res.get("record") or {}
gate("a relation before the name stays in the topic",
     rec.get("title") == "friend ana", rec.get("title"))

res = teach("remember that my sister is ana")
rec = res.get("record") or {}
gate("the owner's own relation is named as before",
     rec.get("title") == "sister", rec.get("title"))

res = teach("remember that my wifi is net5")
rec = res.get("record") or {}
gate("a topic the registry knows is unchanged",
     rec.get("title") == "wifi", rec.get("title"))

# ---- a question is not a lesson ----
before = len(ctl._read("facts"))
res = teach("what is my locker code?")
after = len(ctl._read("facts"))
gate("a question about the owner writes nothing",
     after == before, "%d -> %d (%s)" % (before, after, res.get("status")))

# ---- and nothing unnamed slipped through ----
for row in ctl._read("facts"):
    if not row.get("title"):
        gate("no record was left without a name", False, row)
        break
else:
    gate("no record was left without a name", True)

# ---- the reply does not call someone else the owner's ----
# The render is the API's, and it is the sentence a person actually reads, so a
# record about Ana must not come back as "your ana".
import rebar_api  # noqa: E402

chap = teach("remember that marco is a plumber from trieste")
gate("a named subject travels with the result",
     (chap.get("named_subject") or "") == "marco", chap.get("named_subject"))
text = rebar_api.render(chap)
gate("the reply does not claim that person as the owner's",
     "your" not in text.lower(), text)
gate("the reply still says what was kept",
     "marco" in text and "plumber" in text, text)

mine = teach("remember that my dental plan is delta")
gate("the owner's own possession is not flagged",
     not mine.get("named_subject"), mine.get("named_subject"))
owned_text = rebar_api.render(mine)
gate("the possessive stays where the owner really owns the subject",
     "your" in owned_text.lower(), owned_text)

print("FACTS-SUBJECT-%s" % ("OK" if fails == 0 else "FAILED"))
sys.exit(1 if fails else 0)
