#!/usr/bin/env python3
"""Source-span plumbing: retrieved hits keep their exact provenance.

The organ hit carries doc_id/version/start/end/section/text. ranked_spans
used to return only (text, header), and the answer payload carried only a
citation string. These gates pin the backward-compatible shape:

  - SpanHit still unpacks/indexes as the old two-tuple, and its text is a
    str subclass that survives consumer branches rebuilding (text, header);
  - RustOrgan.ranked_spans attaches the full hit;
  - cited_material.note_archive/record_from_stash keeps doc_id/version/
    start/end next to the passage, and a legacy 3-tuple still records;
  - an uncited answer records no evidence.

Run: .venv/bin/python tool_system/docplumb_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

from organ.consumer.span_hit import SpanHit, HitText  # noqa: E402
from organ.consumer.rust_organ import RustOrgan  # noqa: E402
import cited_material as cm  # noqa: E402

fails = [0]


def gate(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " :: " + str(note)[:300]))
    if not ok:
        fails[0] += 1


HIT = {"doc_id": "rules11", "version": 2, "start": 10, "end": 42,
       "section": "Q11: the audit gate", "text": "the audit gate watches churn"}

# 1. the pair is still the old tuple, and it carries the hit.
pair = SpanHit(HIT["text"], "rules11.md", HIT)
text, header = pair
gate("unpacks as the old two-tuple", (text, header) == (HIT["text"], "rules11.md"),
     pair)
gate("indexes like a tuple", pair[0] == HIT["text"] and len(pair) == 2, pair)
gate("carries the organ hit", pair.hit == HIT, pair.hit)
gate("text survives a rebuilt pair", getattr((pair[0], pair[1])[0], "hit", None) == HIT,
     type(pair[0]))
gate("evidence names the exact span",
     pair.evidence == {"doc_id": "rules11", "version": 2, "start": 10,
                       "end": 42, "section": HIT["section"], "text": HIT["text"]},
     pair.evidence)

# 2. rust_organ.ranked_spans attaches the hit without a second search.
class Fake(RustOrgan):
    def search_hits(self, query, k=10, doc_ids=None):
        return [dict(HIT)]

fake = object.__new__(Fake)
spans = fake.ranked_spans("audit", k=1)
gate("RustOrgan.ranked_spans keeps hit fields",
     len(spans) == 1 and spans[0].hit == HIT
     and spans[0][1] == "rules11", spans)

# 3. cited_material stores the coordinates with the passage.
cm.STORE = os.path.join(tempfile.mkdtemp(prefix="docplumb_"), "cm.json")
cm.note_archive("q", [("body", "rules11.md", "", HIT)], ["rules11.md > Q11"])
entry = cm.record_from_stash("u", "q", {"status": "done", "tool": "docs"})
gate("record_from_stash returns evidence",
     entry and entry.get("evidence") == [HIT], entry)
gate("passage keeps the coordinates",
     entry["passages"][0].get("doc_id") == "rules11"
     and entry["passages"][0].get("start") == 10
     and entry["passages"][0].get("end") == 42,
     entry["passages"][0])
gate("stored entry reads back with evidence",
     (cm.cited_material("u", 1) or {}).get("evidence") == [HIT],
     cm.cited_material("u", 1))

# 4. a legacy triple still records, with no invented coordinates.
cm.note_archive("q2", [("plain passage", "a.md", "sec")], ["a.md > sec"])
legacy = cm.record_from_stash("u", "q2", {"status": "done", "tool": "docs"})
gate("legacy three-tuple still records",
     legacy and legacy["passages"][0]["file"] == "a.md"
     and "doc_id" not in legacy["passages"][0]
     and not legacy.get("evidence"), legacy)

# 5. an uncited answer records nothing.
cm.note_archive("q3", [], [])
gate("uncited answer records nothing",
     cm.record_from_stash("u", "q3", {"status": "done", "tool": "docs"}) is None)

print("DOCPLUMB-OK" if not fails[0] else "DOCPLUMB-FAIL %d" % fails[0])
sys.exit(1 if fails[0] else 0)
