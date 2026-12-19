"""What did the store believe on a given day, and does it say why not?

An as-of read is a claim about a moment, not a filter anyone can eyeball. The
gates below fix the window's edges: a memory recorded after the moment was not
believed then, one whose end has passed was not believed after it, one that
claims to have been true since March is believed in June even though it was
recorded in December, a bare date means the end of that day, and a moment this
cannot read is refused rather than answered at the wrong time.

The store is a stand-in: this test is about the arithmetic of a window, so it
must not depend on a real totem store being writable on the machine running it.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebar_api  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:200]))
    if not cond:
        fails += 1


def item(mid, created, valid_from=None, valid_to=None):
    # A row the REBAR writers would have produced: every mirrored memory
    # carries its owner, and an unowned row is legacy that the ownership
    # policy may hide. The stand-in store must speak the real rows' shape, or
    # these gates measure the policy instead of the window arithmetic.
    return {"id": mid, "type": "observation",
            "title": "rebar fact: wifi (user:probe)",
            "statement": "the wifi here is called %s" % mid,
            "tags": ["rebar", "memory:factual", "user:probe"],
            "confidence": 0.9,
            "createdAt": created,
            "validFrom": valid_from,
            "validTo": valid_to,
            "metadata": {"observation": "wifi", "rebar_user": "probe"}}

class FakeStore:
    """The two searches _recall makes, over a fixed set of memories."""

    def __init__(self, items):
        self.items = items
        self.expired = []

    def memory_search(self, query, tags=None, limit=10, include_expired=False,
                      **kw):
        self.expired.append(include_expired)
        return list(self.items)


OLD = item("old-open", "2026-11-01T10:00:00+00:00")
RECENT = item("recent", "2026-12-08T18:00:00+00:00")
SUPERSEDED = item("superseded", "2026-10-01T10:00:00+00:00",
                  valid_to="2026-11-20T00:00:00+00:00")
SINCE_MARCH = item("since-march", "2026-12-01T10:00:00+00:00",
                   valid_from="2026-03-01T00:00:00+00:00")
ALL = [OLD, RECENT, SUPERSEDED, SINCE_MARCH]


def recall(as_of=None, items=None):
    store = FakeStore(list(items if items is not None else ALL))

    class FakeCtl:
        user = "probe"

        def _totem(self):
            return store

    rebar_api.ctl = lambda: FakeCtl()
    doc = rebar_api._recall("what is my wifi", as_of=as_of)
    doc["_store"] = store
    return doc


def names(doc):
    return sorted(i.get("id") for i in doc.get("items") or [])


# ---- the window's edges ----
doc = recall("2026-11-15")
gate("a memory recorded later was not believed then",
     "recent" not in names(doc), names(doc))
gate("a memory recorded earlier and never ended was",
     "old-open" in names(doc), names(doc))
gate("a memory that claims to have been true since March is believed in June",
     names(recall("2026-06-01")) == ["since-march"],
     names(recall("2026-06-01")))
gate("a memory whose end has passed is dropped after it",
     "superseded" not in names(recall("2026-12-05")), names(recall("2026-12-05")))
gate("the same memory is kept before its end",
     "superseded" in names(doc), names(doc))

# ---- what a bare date means ----
doc = recall("2026-12-08")
gate("a bare date reaches the end of that day",
     "recent" in names(doc), names(doc))
doc = recall("2026-12-08T17:00:00+00:00")
gate("a full timestamp is taken as given",
     "recent" not in names(doc), names(doc))

# ---- refusals and counts ----
doc = recall("last tuesday")
gate("a moment it cannot read is refused, not guessed",
     bool(doc.get("error")) and not doc.get("items"), doc.get("error"))
doc = recall("2026-11-15")
gate("what was excluded is counted, not dropped in silence",
     (doc.get("dropped") or 0) == 1 and doc.get("asked") == 4,
     "dropped=%s asked=%s" % (doc.get("dropped"), doc.get("asked")))
gate("the refusal-question is told apart from the honest nothing",
     "nothing was believed about that on" in str(
         recall("2026-11-15", items=[RECENT]).get("note")),
     recall("2026-11-15", items=[RECENT]).get("note"))

# ---- without a moment, the present is the moment ----
doc = recall()
gate("without as_of a memory that has ended is history, not current",
     names(doc) == ["old-open", "recent", "since-march"], names(doc))
gate("what a current read sets aside is counted, not dropped in silence",
     doc.get("stale") == 1 and not doc.get("dropped"),
     (doc.get("stale"), doc.get("dropped")))
gate("the store is only asked for ended memories when a moment is given",
     not any(recall().get("_store").expired) and
     all(recall("2026-11-15").get("_store").expired),
     str(recall("2026-11-15").get("_store").expired))

print("MEMORY-ASOF-%s" % ("OK" if fails == 0 else "FAILED"))
sys.exit(1 if fails else 0)
