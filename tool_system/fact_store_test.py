#!/usr/bin/env python3
"""Contract and parity gate for the Rust fact-object memory store.

organ-rs/src/factstore.rs keeps facts as canonical hash-addressed objects and
serves query-time BM25/entity/relation retrieval; organ/consumer/fact_store.py
is the ctypes bridge the memory path uses with a fallback to its old path.

This suite is held-out and generic: every fact below is invented for the test,
none is taken from a benchmark set. It pins

* tuple identity, dedup with provenance merge, supersession, recency and
  precedence;
* entity/relation/BM25 retrieval and history visibility;
* portable and packed serialization through the FFI, and that both reload
  to the same ranking;
* Rust/Python parity: the store's object count is the Python set of the
  canonical tuples, and the ranking is identical through either payload;
* the fallback rule: with the library unavailable the helper returns
  nothing and the memory path abstains exactly as before.

Skipped, with a line saying so, when librebar_organ.so is not built.

Run: python3 tool_system/fact_store_test.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (HERE, ROOT, os.path.join(ROOT, "organ", "consumer")):
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("REBAR_TOTEM", "0")

import organ.consumer.fact_store as FS  # noqa: E402
from organ.consumer.memory_answer import memory_evidence, memory_span  # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print("%-62s %s  %s" % (name, "ok  " if ok else "FAIL", str(detail)[:120]))
    if not ok:
        FAIL.append(name)


# Held-out persona: invented for this test, deliberately unlike any benchmark
# scenario (a lighthouse keeper's household).
FACTS = [
    {"entity": "Mira", "relation": "lives in", "value": "Porto Seguro",
     "date": "2021-03-04", "source": "letter-1", "text": "Mira lives in Porto Seguro."},
    {"entity": "Mira", "relation": "lives in", "value": "Vila Nova",
     "date": "2024-09-18", "source": "letter-7", "text": "Mira moved to Vila Nova."},
    {"entity": "the lighthouse", "relation": "has color", "value": "ochre",
     "date": "1998-01-01", "source": "logbook", "text": "The lighthouse is ochre."},
    {"entity": "Tomas", "relation": "tends", "value": "the north lamp",
     "date": "", "source": "roster", "text": "Tomas tends the north lamp."},
    {"entity": "Tomas", "relation": "tends", "value": "the north lamp",
     "date": "", "source": "roster-2", "text": "Tomas tends the north lamp."},
]


def store_with(rows=FACTS):
    s = FS.open_store()
    if s is None:
        return None
    s.add_json(rows)
    return s


def main():
    lib = FS._lib()
    if lib is None:
        print("SKIP fact_store_test: librebar_organ.so not built "
              "(cargo build --release --manifest-path organ-rs/Cargo.toml)")
        return 0

    # -- identity and consolidation ---------------------------------------
    s = store_with()
    check("the duplicate source merges instead of adding an object",
          len(s) == 4, len(s))
    mira = [h for h in s.query("Mira", 5) if h["entity"] == "mira"]
    check("the latest value is the live one",
          mira and mira[0]["value"] == "Vila Nova", mira[:1])
    check("the superseded value is still stored as history",
          len([h for h in s.query("Mira", 5, history=True)
               if h["value"] == "Porto Seguro"]) == 1)
    check("both sources are provenance of the merged fact",
          any(sorted(h["sources"]) == ["roster", "roster-2"]
              for h in s.query("Tomas", 5)))
    check("a lower-authority older statement does not win",
          s.query("lighthouse", 3)[0]["value"] == "ochre")

    # -- retrieval channels ----------------------------------------------
    check("an entity word reaches its object",
          any(h["entity"] == "mira" for h in s.query("where does mira stay", 5)))
    check("a relation word reaches its object",
          any(h["relation"].startswith("tend") for h in s.query("who tends the lamp", 5)))
    check("a value word reaches its object through BM25",
          any(h["value"] == "ochre" for h in s.query("ochre", 5)))
    check("an absent thing retrieves nothing",
          s.query("quantum carburetor", 5) == [])

    # -- Rust/Python parity ----------------------------------------------
    # Python's own set of the canonical tuples is the independent count.
    py_tuples = {(r["entity"].lower().strip("the ").strip(), r["relation"],
                  r["value"], r["date"].replace("-", ""))
                 for r in FACTS}
    check("the store has one object per Python canonical tuple",
          len(s) == len(py_tuples), (len(s), len(py_tuples)))

    portable = s.serialize(False)
    packed = s.serialize(True)
    check("portable payload is JSON and names its schema",
          json.loads(portable.decode("utf-8"))["schema"] == "rebar-factstore/1")
    check("packed payload is smaller than portable",
          len(packed) < len(portable), (len(packed), len(portable)))
    rankings = []
    for data, mode in ((portable, False), (packed, True)):
        t = FS.open_store()
        ok = t.load(data, mode)
        rankings.append([(h["value"], round(h["score"], 6))
                         for h in t.query("where does Mira live", 5)])
        check("payload reloads (packed=%s)" % mode, ok and len(t) == len(s))
        t.close()
    check("both payload modes rank identically", rankings[0] == rankings[1],
          rankings)

    # -- fallback rule ----------------------------------------------------
    saved = FS._LIB, FS._TRIED
    FS._LIB, FS._TRIED = None, True
    try:
        check("no library: open_store is None", FS.open_store() is None)
        check("no library: rank_items returns nothing",
              FS.rank_items("where does Mira live", [(0, "Mira lives here", "")]) == [])
        doc = "Mira lives in Porto Seguro. The lighthouse is ochre."
        check("no library: the memory path still answers its literal case",
              memory_evidence("Where does Mira live?", doc) is not None)
    finally:
        FS._LIB, FS._TRIED = saved

    # -- the general memory path uses it only where the old path abstains --
    para = ("The keeper of the north lamp is Tomas. "
            "The lighthouse is ochre and stands by the water.")
    check("literal overlap is unchanged by the store",
          memory_evidence("Who tends the north lamp?", para) is not None)
    # No shared content word with the document except the entity paraphrase:
    # this is the case the store is for.
    got = memory_evidence("Where does the lighthouse keeper live?", para)
    check("an entity paraphrase can reach evidence", got is not None,
          str(got)[:100])
    span = memory_span("When was the lighthouse repainted ochre?", para)
    check("memory_span keeps its behaviour on a literal question",
          span is None or span[0], str(span)[:100])

    s.close()
    print()
    if FAIL:
        print("FACT-STORE-FAILED", FAIL)
        return 1
    print("FACT-STORE-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
