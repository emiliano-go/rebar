"""A question that shares no word with a memory can still reach it, and says how.

The store matches words, so "what is my slogan" returns nothing against a memory
titled motto however plainly it means the same thing. A curated list of everyday
equivalents is put in front of the probe, and the same list decides whether a
memory the store returned actually answers the question, because a memory
fetched through a synonym and then dropped for sharing no word with the sentence
as spoken would leave the feature doing nothing at all.

The store here is a stand-in that matches words the way the real one does, so
what is under test is the reading of a question rather than an environment.
"""
import os
import re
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


def memory(mid, title, statement):
    return {"id": mid, "type": "observation", "title": title,
            "statement": statement, "tags": ["rebar"], "confidence": 0.9,
            "createdAt": "2026-11-01T10:00:00+00:00", "validFrom": None,
            "validTo": None, "metadata": {}, "evidence": []}


ITEMS = [
    memory("m-wifi", "rebar fact: wifi", "wifi is net5"),
    memory("m-plate", "rebar fact: plate", "plate is ABC 123"),
    memory("m-motto", "rebar fact: motto", "motto is keep the gate shut"),
    memory("m-van", "rebar fact: vehicle", "vehicle is a blue panel van"),
    memory("m-ticket", "rebar fact: ticket", "price was twelve"),
]


class LexicalStore:
    """The store's search as the product uses it: memories sharing a word."""

    def __init__(self, items):
        self.items = items

    def memory_search(self, query, tags=None, limit=10, include_expired=False,
                      **_rest):
        # the product's own content words, so a stop word like "is" cannot stand
        # in for a match the real store would never make
        wanted = set(rebar_api._recall_words(query))
        hits = []
        for item in self.items:
            hay = set(w for w in re.findall(
                r"[a-z0-9]+",
                ("%s %s" % (item["title"], item["statement"])).lower())
                if len(w) >= 4)
            if wanted & hay:
                hits.append(dict(item))
        return hits[:limit]


class FakeCtl:
    def __init__(self, store):
        self._store = store

    def _totem(self):
        return self._store


def ask(store, question):
    rebar_api.ctl = lambda: FakeCtl(store)
    return rebar_api._recall(question)


def ids(doc):
    return [i["id"] for i in (doc.get("items") or [])]


store = LexicalStore(ITEMS)

# the gap itself: the everyday word reaches nothing on its own
gate("the store alone finds nothing for the everyday word",
     store.memory_search("what is my slogan") == [],
     store.memory_search("what is my slogan"))

# a plain question still works and is not dressed up as a synonym
doc = ask(store, "what is my motto")
gate("a plain question still finds its memory", ids(doc)[:1] == ["m-motto"],
     ids(doc))
gate("a plain match is not called a synonym",
     doc["items"] and not doc["items"][0].get("reachedBy"),
     doc["items"][0].get("reachedBy") if doc["items"] else None)

# the paraphrase
doc = ask(store, "what is my slogan")
gate("an everyday word reaches the memory", ids(doc)[:1] == ["m-motto"],
     ids(doc))
gate("the trail says which word reached it",
     bool(doc["items"]) and "motto" in (doc["items"][0].get("reachedBy") or []),
     doc["items"][0].get("reachedBy") if doc["items"] else None)

doc = ask(store, "what is the name of my network")
gate("a network question reaches the wifi memory", ids(doc)[:1] == ["m-wifi"],
     ids(doc))

# what expansion must not do: invent an answer
doc = ask(store, "what is my passport number")
gate("an absent thing stays absent", not doc["answerable"] and not ids(doc),
     doc.get("note"))
doc = ask(store, "what is my kettle")
gate("a word the store knows nothing about stays absent",
     not doc["answerable"], doc.get("note"))

# one step only: a synonym of a synonym is not followed
expanded = rebar_api._recall_expand("what did i spend")
gate("expansion takes one step, not two",
     "cost" in expanded and "price" not in expanded, expanded)
gate("an item only reachable in two steps is not pulled in",
     "m-ticket" not in ids(ask(store, "what did i spend")),
     ids(ask(store, "what did i spend")))

print("MEMORY-PARAPHRASE-%s" % ("OK" if fails == 0 else "FAILED"))
sys.exit(1 if fails else 0)
