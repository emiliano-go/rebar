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


# The Rust organ is the only retrieval path, so it is wired by default when
# the binary exists; the switch is an explicit opt-out, not an opt-in.
_saved = {k: os.environ.get(k) for k in
          ("REBAR_ORGAN_RS", "REBAR_ORGAN_RS_BIN", "REBAR_ORGAN_RS_ARCHIVE")}
try:
    for _k in _saved:
        os.environ.pop(_k, None)
    os.environ["REBAR_ORGAN_RS_BIN"] = sys.executable
    gate("an existing binary wires the organ by default", RO.enabled())
    gate("from_env builds the organ by default",
         RO.RustOrgan.from_env() is not None)
    os.environ["REBAR_ORGAN_RS"] = "0"
    gate("0 opts out even with a binary", not RO.enabled())
    gate("from_env honours the opt-out", RO.RustOrgan.from_env() is None)
    os.environ.pop("REBAR_ORGAN_RS")
    os.environ["REBAR_ORGAN_RS_BIN"] = os.path.join(
        tempfile.gettempdir(), "no-such-rebar-organ")
    gate("no binary and no archive stays off", not RO.enabled())
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(
        tempfile.gettempdir(), "organ")
    gate("naming the archive opts in", RO.enabled())
    os.environ["REBAR_ORGAN_RS"] = "0"
    gate("an explicit 0 still opts out", not RO.enabled())
finally:
    for _k, _v in _saved.items():
        if _v is None:
            os.environ.pop(_k, None)
        else:
            os.environ[_k] = _v


binary = RO.find_binary()
if not binary:
    print("SKIP search_batch daemon gate (no rebar-organ binary)")
    sys.exit(1 if fails else 0)

# Relative time in a query anchors on the question's day, never the clock.
_prev = os.environ.get("REBAR_BASE_DATE")
os.environ["REBAR_BASE_DATE"] = "2026-03-15"
gate("anchor reads the question date", RO.anchor_iso() == "2026-03-15",
     RO.anchor_iso())
os.environ["REBAR_BASE_DATE"] = "not-a-date"
gate("an unparseable anchor resolves nothing", RO.anchor_iso() is None,
     RO.anchor_iso())
if _prev is None:
    os.environ.pop("REBAR_BASE_DATE", None)
else:
    os.environ["REBAR_BASE_DATE"] = _prev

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
