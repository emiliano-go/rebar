"""An exported memory can be put back, and comes back the same.

Portability is only real if the copy is an inverse of the original. That means
more than the titles: the type rules a memory is checked against, the window it
was true, the evidence it rests on and who asserted it all have to survive the
round trip, or the import produces a store that merely looks like the old one.

Run with the sibling tools repo on the path:

    PYTHONPATH=/home/eclipse/Documents/GitHub/rebar-mcp python3 memory_import_test.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SRC = tempfile.mkdtemp(prefix="import_src_")
DEST = tempfile.mkdtemp(prefix="import_dest_")
THIRD = tempfile.mkdtemp(prefix="import_third_")
os.environ["REBAR_TOTEM"] = "1"
os.environ["REBAR_TOTEM_PROJECT"] = SRC
os.environ["REBAR_DATA_ROOT"] = tempfile.mkdtemp(prefix="import_data_")

import memory_import  # noqa: E402
import rebar_api  # noqa: E402
import totem_client  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:300]))
    if not cond:
        fails += 1


def seed():
    """Three memories whose class, window, evidence and metadata all differ."""
    client = totem_client.TotemClient(project=SRC)
    client.memory_create(
        mtype="observation",
        title="rebar fact: wifi (user:probe)",
        statement="probe's wifi is net5",
        tags=["rebar", "memory:factual", "topic:wifi"],
        metadata={"observation": "probe's wifi is net5"},
        evidence=[{"path": "/tmp/wifi.txt", "contentHash": "abc123",
                   "capturedAt": "2026-12-08T00:00:00Z",
                   "startLine": 1, "endLine": 3}],
        confidence=0.9)
    client.memory_create(
        mtype="gotcha",
        title="the old reacharound",
        statement="the old reacharound was replaced",
        tags=["rebar", "memory:procedural"],
        metadata={"gotcha": "the old reacharound was replaced"},
        valid_from="2026-01-01T00:00:00Z",
        valid_to="2026-06-01T00:00:00Z")
    client.memory_create(
        mtype="architecture",
        title="memory is imported through the client",
        statement="an import writes with the same client the organ writes with",
        tags=["rebar", "memory:documentary"],
        metadata={"component": "memory_import",
                  "responsibility": "bring an exported memory back"})


def items_of(store):
    """Every REBAR-tagged item in a store, by title, history included.

    Expired items are read too: a live search hides what is no longer true, and
    checking a copy of the record against a view that hides half of it would
    pass while the import quietly dropped every superseded memory.
    """
    hits = totem_client.TotemClient(project=store).memory_search(
        query="", tags=["rebar"], limit=50,
        include_expired=True, include_stale=True) or []
    return {h.get("title"): h for h in hits if isinstance(h, dict)}


seed()
doc = rebar_api._memory_export()

gate("the export names its format and count",
     doc.get("format") == "rebar.memory/v1" and doc.get("count") == 3, doc.get("count"))
gate("every exported item carries the metadata its type is checked against",
     all(isinstance(i.get("metadata"), dict) and i["metadata"]
         for i in doc.get("items") or []),
     [(i.get("title"), bool(i.get("metadata"))) for i in doc.get("items") or []])
gate("evidence travels as objects with hashes, not as bare paths",
     any(isinstance(e, dict) and e.get("contentHash")
         for i in doc.get("items") or []
         for e in (i.get("evidenceDetail") or [])))
gate("the export says who asserted each item",
     all(i.get("assertedBy") for i in doc.get("items") or []),
     [i.get("assertedBy") for i in doc.get("items") or []])

report = memory_import.import_document(doc, store=DEST, write=True)
gate("a round trip creates every item", report["created"] == 3, report)
gate("nothing failed on a faithful import", report["failed"] == 0 and report["ok"],
     [i for i in report["items"] if i["action"] == "failed"])

back = items_of(DEST)
gate("the same three titles are in the destination", len(back) == 3, sorted(back))
gate("the class survives, so the four systems still read the same",
     all((back.get(t) or {}).get("type") for t in back), back.keys())

got = back.get("the old reacharound") or {}
gate("the window a memory was true survives",
     str(got.get("validTo") or got.get("valid_to") or "").startswith("2026-06-01"),
     got.get("validTo") or got.get("valid_to"))

arch = back.get("memory is imported through the client") or {}
gate("typed metadata survives, so the item still satisfies its own rules",
     ((arch.get("metadata") or {}).get("component")) == "memory_import",
     arch.get("metadata"))

obs = back.get("rebar fact: wifi (user:probe)") or {}
hashes = [e.get("contentHash") for e in (obs.get("evidence") or [])
          if isinstance(e, dict)]
gate("evidence survives with the hash that makes it checkable",
     "abc123" in hashes, obs.get("evidence"))

again = memory_import.import_document(doc, store=DEST, write=True)
gate("importing the same document twice adds nothing",
     again["created"] == 0 and again["skipped"] == 3, again)

dry = memory_import.import_document(doc, store=THIRD, write=False)
gate("a dry run reports what it would do", dry["created"] == 3, dry["created"])
gate("a dry run writes nothing", items_of(THIRD) == {}, items_of(THIRD))

bad = memory_import.import_document({"format": "something/else"}, store=THIRD,
                                    write=True)
gate("a document from somewhere else is refused",
     bad["ok"] is False and "rebar.memory/v1" in (bad.get("reason") or ""),
     bad.get("reason"))

mixed = {"format": "rebar.memory/v1", "items": [
    {"type": "architecture", "title": "no component",
     "statement": "an architecture item with no metadata", "tags": ["rebar"]},
    {"type": "observation", "title": "fine", "statement": "a plain observation",
     "tags": ["rebar"], "metadata": {"observation": "a plain observation"}}]}
half = memory_import.import_document(mixed, store=THIRD, write=True)
gate("an item that cannot satisfy its type fails and says why",
     half["failed"] == 1 and "component" in (
         (half["items"][0].get("reason") or "")), half["items"][0])
gate("the rest of a document still lands", half["created"] == 1, half)

# The export states a format name and the importer reads one. The organ serves
# both, so if those two strings ever drift the round trip breaks silently at the
# one step nobody watches: a person's backup quietly refusing their own file.
gate("the organ and the importer name the same format",
     rebar_api.MEMORY_FORMAT == memory_import.FORMAT,
     (rebar_api.MEMORY_FORMAT, memory_import.FORMAT))

print("MEMORY-IMPORT-%s" % ("OK" if fails == 0 else "FAILED"))
sys.exit(1 if fails else 0)
