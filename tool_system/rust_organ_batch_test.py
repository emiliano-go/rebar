#!/usr/bin/env python3
"""Daemon-level gate for ``search_batch``: one round trip, same hit lists.

The suite needs a built ``rebar-organ`` binary; without one it reports SKIP
and passes, like the other organ-dependent suites.  It ingests two tiny
invented documents into a throwaway archive, asks for two subqueries in one
batch, and checks the batch reply is exactly the per-query replies - plus
the per-subquery document scope and the fallback path an older binary takes.
"""
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import rust_organ as RO  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


binary = RO.find_binary()
if not binary:
    print("SKIP search_batch daemon gate (no rebar-organ binary)")
    sys.exit(0)

tmp = tempfile.mkdtemp(prefix="organ-batch-", dir=os.environ.get("TMPDIR"))
archive = os.path.join(tmp, "archive")
org = RO.RustOrgan(binary, archive)
try:
    org.ensure()
    docs = {
        "plumbing.md": "# Plumbing\nThe plumber charge was 42 dollars.\n",
        "harbour.md": "# Harbour\nWhen the harbour master leaves the relief team takes over.\n",
        "garden.md": "# Garden\nThe garden harbour is quiet in winter.\n",
    }
    paths = []
    for name, body in docs.items():
        p = os.path.join(tmp, name)
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(body)
        paths.append(p)
    org.ingest(*paths)

    queries = ["plumber charge", "harbour master", "nothing matches this"]
    batch = org.search_batch(queries, k=5)
    gate("one list per query", len(batch) == len(queries), len(batch))
    same = True
    for q, hits in zip(queries, batch):
        one = org.search_hits(q, k=5)
        key = lambda h: (h["doc_id"], h["version"], h["start"], h["end"], h["score"])  # noqa: E731
        if [key(h) for h in hits] != [key(h) for h in one]:
            same = False
    gate("batch hits equal per-query hits", same, batch)
    gate("empty batch needs no daemon", org.search_batch([], k=5) == [])

    scoped = org.search_batch(["plumber", "harbour"], k=5,
                              doc_ids=["plumbing"])
    gate("a subquery keeps its document scope",
         bool(scoped[0]) and all(h["doc_id"] == "plumbing" for h in scoped[0])
         and scoped[1] == [], scoped)
    unscoped = org.search_batch(["harbour"], k=5)
    gate("the same query unscoped reaches other docs",
         any(h["doc_id"] != "plumbing" for h in unscoped[0]), unscoped)

    # An older binary advertises no search_batch: the adapter must fall back
    # to per-query searches instead of sending an op the daemon would reject.
    org._caps = frozenset()
    fallback = org.search_batch(["plumber charge", "harbour master"], k=5)
    gate("fallback returns per-query lists",
         len(fallback) == 2 and all(isinstance(h, list) for h in fallback),
         fallback)
finally:
    org.close()
    shutil.rmtree(tmp, ignore_errors=True)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
