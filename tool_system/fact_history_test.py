"""A corrected fact keeps the value it replaced, and both reads agree.

The claim is not that a correction lands. It is that the earlier value stops
being true without stopping existing: the store holds it, marks it superseded,
records a typed edge to its successor, and an as-of read at a moment before the
correction still reaches it while a question about now does not.

This used to be an overwrite. The mirror called it a supersede while replacing
the statement in place, so the only surviving history was this tool's own copy of
the record and the store could not answer "what did I say it was before" at all.

The store is a temporary project, and the fact is a probe value, so nothing here
touches the owner's memory.
"""

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

DATA = tempfile.mkdtemp(prefix="fact_history_data_")
STORE = tempfile.mkdtemp(prefix="fact_history_store_")
os.environ["REBAR_TOTEM"] = "1"
os.environ["REBAR_TOTEM_PROJECT"] = STORE

import rebar_api  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402
from totem_client import TotemClient  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:200]))
    if not cond:
        fails += 1


ctl = tool_ctl.ToolCtl(user="probe", data=DATA)
client = ctl._totem()
rebar_api.ctl = lambda: ctl


def taught(sentence):
    got = ctl.handle(sentence)
    if got.get("status") == "pending_confirm":
        # re-teaching a fact is supervised: the product asks before it changes
        # something a person already said, and this test goes through that gate
        # rather than around it
        got = ctl.handle("confirm")
    return got.get("status"), got.get("reason")


def stored():
    """Every item the mirror wrote, including the ones that stopped being true."""
    return client.memory_search(query="", tags=["rebar"], limit=100,
                                include_stale=True, include_expired=True) or []


def with_value(value, items=None):
    hits = stored() if items is None else items
    return [h for h in hits if value in str(h.get("statement") or "")]


status, reason = taught("Remember that my wifi is net4")
gate("the fact was taught", status == "done", (status, reason))
first = with_value("net4")
gate("teaching writes one memory", len(first) == 1, len(first))
old = first[0] if first else {}

status, reason = taught("Remember that my wifi is net5")
gate("the correction was accepted", status == "done", (status, reason))

second = with_value("net5")
gate("the correction is a new memory", len(second) == 1, len(second))
new = second[0] if second else {}

again = with_value("net4")
gate("the value it replaced is still in the store", len(again) == 1, len(again))
old_now = again[0] if again else {}
gate("the replaced value is marked superseded",
     str(old_now.get("status") or "") == "superseded", old_now.get("status"))
gate("the replaced value was closed rather than deleted",
     bool(old_now.get("validTo")), old_now.get("validTo"))
gate("the two memories are different records",
     old.get("id") and new.get("id") and old.get("id") != new.get("id"),
     (old.get("id"), new.get("id")))

edges = (client.memory_relations(new["id"]) or []) if new.get("id") else []
kinds = [(e.get("kind"), e.get("to_id")) for e in edges
         if isinstance(e, dict)]
gate("the store records a typed edge from the new value to the old one",
     ("supersedes", old.get("id")) in kinds, kinds)

# A question about now reaches only what still holds.
now = rebar_api._recall("what is my wifi")
now_ids = [i.get("id") for i in now.get("items") or []]
gate("a question about now answers with the current value",
     new.get("id") in now_ids, now_ids)
gate("a question about now does not answer with the replaced value",
     old.get("id") not in now_ids, now_ids)
gate("the store stops offering a closed value to a plain search",
     old.get("id") not in [h.get("id") for h in
                           (client.memory_search("wifi", tags=["rebar"],
                                                 limit=10) or [])],
     [h.get("id") for h in (client.memory_search("wifi", tags=["rebar"],
                                                 limit=10) or [])])
gate("a value called superseded is refused even with no end recorded",
     rebar_api._memory_is_past({"status": "superseded", "validTo": None}) and
     not rebar_api._memory_is_past({"status": "active", "validTo": None}),
     "the guard the store does not provide by itself")

panel = rebar_api._memory_payload()
gate("the panel lists the current value and not the replaced one",
     panel.get("total") == 1 and panel.get("past") == 1,
     (panel.get("total"), panel.get("past")))

# A question about before the correction still reaches what was said then.
start = old.get("validFrom") or old.get("createdAt")
then = rebar_api._recall("what is my wifi", as_of=start)
then_ids = [i.get("id") for i in then.get("items") or []]
gate("an as-of read at the moment it was taught reaches the old value",
     old.get("id") in then_ids, (start, then_ids))
gate("the as-of read says which moment it answered for",
     bool(then.get("asOf")), then.get("asOf"))

# Two corrections make a chain rather than a pair.
status, reason = taught("Remember that my wifi is net6")
gate("a second correction was accepted", status == "done", (status, reason))
chain = with_value("net6")
gate("the second correction is its own memory", len(chain) == 1, len(chain))
latest = chain[0] if chain else {}
edges2 = (client.memory_relations(latest["id"]) or []) if latest.get("id") else []
gate("the second correction supersedes the first correction",
     ("supersedes", new.get("id")) in
     [(e.get("kind"), e.get("to_id")) for e in edges2 if isinstance(e, dict)],
     [(e.get("kind"), e.get("to_id")) for e in edges2 if isinstance(e, dict)])
gate("the history holds all three values",
     len(with_value("net4")) + len(with_value("net5")) + len(with_value("net6")) == 3,
     len(stored()))
gate("only the last value is current",
     rebar_api._memory_payload().get("total") == 1,
     rebar_api._memory_payload().get("total"))

print("FACT-HISTORY-%s" % ("OK" if fails == 0 else "FAILED"))
sys.exit(1 if fails else 0)
