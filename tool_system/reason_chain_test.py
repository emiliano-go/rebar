#!/usr/bin/env python3
"""reason_chain: generated fact graphs, both phrasings, held-out by seed.

Every graph is built from a seed at run time - entities, relations, hop count
and case are drawn, and the expected endpoint is computed by following the
same drawn edges with plain dict lookups, never by calling the code under
test. The cases are therefore not a list anyone can tune to.

What is checked:
  * possessive ("Solar's provider's provider") and "of" ("the provider of
    the provider of Solar") chains agree, for 2..MAX_FACT_HOPS hops;
  * multi-word entities survive both phrasings;
  * a chain that breaks in the middle reports the stop and returns no
    record - an earlier hop is never the answer;
  * one relation is not a chain (the ordinary query path owns it);
  * an "of" phrase that is arithmetic ("the average of the sum of 4 and 5")
    is not claimed as a fact chain;
  * a cycle terminates at MAX_FACT_HOPS instead of walking forever.

Run: python3 tool_system/reason_chain_test.py
"""
import random
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from core_py.reason_chain import MAX_FACT_HOPS, facts_chain  # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    if not ok:
        FAILS.append(name)
        print("FAIL %-56s %r" % (name, detail)[:300])


RELATIONS = ["provider", "owner", "supplier", "manager", "backup"]
ENTITIES = ["Solar", "Solaris LTD", "Helios Energy", "Ana Maria",
            "Northwind", "Contoso Ltd", "Acme", "Globex"]


def build(rng, n_edges=30):
    """A random edge map plus the records that hold it."""
    edges = {}
    records = []
    for _ in range(n_edges):
        ent = rng.choice(ENTITIES)
        rel = rng.choice(RELATIONS)
        val = rng.choice([e for e in ENTITIES if e != ent])
        edges[(ent.lower(), rel)] = val
        records.append({"title": "%s's %s" % (ent, rel), "value": val})
    return edges, records


def possessive(entity, rels):
    return "who is %s%s" % (entity, "".join("'s " + r for r in rels))


def of_form(entity, rels):
    return "who is the %s of %s" % (" of the ".join(reversed(rels)), entity)


def expected(edges, entity, rels):
    cur = entity
    for rel in rels:
        cur = edges.get((cur.lower(), rel))
        if cur is None:
            return None
    return cur


def chain_ok(edges, records, entity, rels, form, label):
    text = possessive(entity, rels) if form == "poss" else of_form(entity, rels)
    got = facts_chain(records, text)
    want = expected(edges, entity, rels)
    if want is None:
        gate("%s %s %s stops with no record" % (label, form, rels),
             got is not None and got["mode"] == "none" and not got["records"]
             and got["started"], got)
        return
    gate("%s %s %s -> %s" % (label, form, rels, want),
         got is not None and got["mode"] == "act"
         and got["records"] and got["records"][-1].get("value") == want, got)


def main():
    rng = random.Random(20261218)
    counts = {"poss": 0, "of": 0, "stop": 0}
    for trial in range(40):
        edges, records = build(rng)
        starts = [e for e in ENTITIES if any(k[0] == e.lower() for k in edges)]
        for entity in starts:
            avail = [r for (e, r) in edges if e == entity.lower()]
            if not avail:
                continue
            for hops in range(2, MAX_FACT_HOPS + 1):
                rels = [rng.choice(avail)]
                rels += [rng.choice(RELATIONS) for _ in range(hops - 1)]
                for form in ("poss", "of"):
                    chain_ok(edges, records, entity, rels, form, "t%d" % trial)
                    counts[form] += 1
                # Break the chain on purpose: a relation the vertex does not
                # have. The walk must stop, not answer the hop before it.
                broken = rels[:-1] + ["nonexistent"]
                text = possessive(entity, broken)
                got = facts_chain(records, text) or {}
                # The walk stops at the first hop it cannot read, which may be
                # an edge the random graph lacks before the injected one: the
                # contract is the stop and the missing record, not which hop.
                gate("broken chain reports the stop without a record",
                     got.get("mode") == "none" and not got.get("records")
                     and got.get("started")
                     and "no fact for" in " ".join(got.get("steps") or []),
                     got)
                counts["stop"] += 1

    # One relation is the ordinary query, in either phrasing.
    edges, records = build(random.Random(7))
    gate("a single possessive relation is not a chain",
         facts_chain(records, "who is Solar's provider") is None)
    gate("a single 'of' relation is not a chain",
         facts_chain(records, "who is the provider of Solar") is None)
    # Arithmetic has the "of" shape and must stay with the calculator.
    gate("an arithmetic 'of' phrase is not claimed",
         facts_chain(records, "what is the average of the sum of 4 and 5")
         is None)
    gate("a chain with no matching facts is not claimed",
         facts_chain([], "who is the provider of the owner of Nobody")
         is None)

    # A cycle terminates at the cap; the steps say it hit the limit.
    cyc = [{"title": "Zed's next", "value": "Yan"},
           {"title": "Yan's next", "value": "Zed"}]
    got = facts_chain(cyc, "Zed's next's next's next's next's next")
    gate("a cycle stops at MAX_FACT_HOPS",
         got is not None and got["mode"] == "act"
         and len(got["steps"]) == MAX_FACT_HOPS, got)

    # A pasted blob is not a chain, and reading it must stay linear. The
    # token patterns are bounded because an unbounded \w* before a required
    # " of " backtracked over every split of a long word: a 20 KB token took
    # more than twenty seconds.
    import time
    blob = "x" * 20000
    t0 = time.monotonic()
    got = facts_chain([], blob)
    took = time.monotonic() - t0
    gate("a long unbroken token is not a chain and is read in bounded time",
         got is None and took < 5, "%.2fs" % took)

    print("REASON-CHAIN-DONE %d checks, %d failed"
          % (counts["poss"] + counts["of"] + counts["stop"] + 6, len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
