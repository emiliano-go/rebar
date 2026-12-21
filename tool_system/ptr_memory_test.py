"""Unit tests for the external pointer-copy memory (no model, no data).

Run: python tool_system/ptr_memory_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ptr_memory as PM  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    if not cond:
        FAILS.append("%s %s" % (name, detail))
    print("%-46s %s" % (name, "ok" if cond else "FAIL " + str(detail)))


def main():
    store = ["my favorite ice cream flavor is mint chip",
             "the meeting is scheduled for tuesday at 10am",
             "my cat is named whiskers"]
    mem = PM.PointerMemory(store, k=2)
    check("items", mem.n_items == 3, mem.n_items)

    # recall: a prompt gram shared with item 0 recalls it first
    ids = mem.recall(b"what is my favorite ice cream")
    check("recall hits the ice-cream item", ids and ids[0] == 0, ids)

    # pointer: a long suffix of a stored sentence continues as stored
    prop = mem.ptr_next(b"favorite ice cream flavor is mint")
    check("pointer finds a match", prop is not None)
    if prop:
        cont, mlen, share, votes = prop
        check("continuation starts with the stored byte",
              cont[0] == ord(" "), (cont, mlen, share, votes))
        check("match length is the suffix length", mlen == 12, mlen)

    # guard: a short/unanimous match is refused by a strict guard
    strict = {"min_len": 20, "min_share": 0.5, "min_votes": 2}
    out, meta = mem.complete(b"favorite ice cream flavor is mint",
                             guard=strict)
    check("strict guard copies nothing", meta["fired"] == 0, meta)

    # guard: a loose guard copies the attested continuation
    loose = {"min_len": 8, "min_share": 0.5, "min_votes": 1}
    out, meta = mem.complete(b"favorite ice cream flavor is mint", guard=loose)
    check("loose guard copies", meta["fired"] > 0, meta)
    check("copied text stays attested",
          out.decode() in "my favorite ice cream flavor is mint chip",
          out)

    # OOV warning: a word the store never uses
    # The warning is "any prompt word absent from the store", so a question
    # word the store never uses ("what") warns even on an in-distribution
    # row - that low precision is the measured behaviour, not a bug.
    check("all-words-known text does not warn",
          not mem.oov_warning("my favorite ice cream flavor"))
    check("question word the store lacks warns",
          mem.oov_warning("what is my favorite ice cream"))
    check("unknown word warns", mem.oov_warning("what about my quantum zorblax"))

    # an empty store is inert, never a crash
    empty = PM.PointerMemory([])
    check("empty store: no pointer", empty.ptr_next(b"anything at all") is None)
    o, m = empty.complete(b"anything at all")
    check("empty store: no copy", o == b"anything at all" and m["fired"] == 0)
    check("empty store: warns", empty.oov_warning("anything at all"))

    # the prior moves exactly one logit entry and copies the row
    row = [0.0] * 300
    new, fired = mem.apply_prior(row, b"favorite ice cream flavor is mint",
                                beta=3.0, guard=loose)
    check("prior fired", fired)
    check("prior did not mutate the input", row == [0.0] * 300)
    check("prior changed one entry",
          sum(1 for a, b in zip(row, new) if a != b) == 1)

    # determinism: same store, same prefix, same answer
    a = mem.complete(b"the meeting is scheduled for tue", guard=loose)[0]
    b = mem.complete(b"the meeting is scheduled for tue", guard=loose)[0]
    check("deterministic", a == b, (a, b))

    print()
    if FAILS:
        print("FAILED %d" % len(FAILS))
        return 1
    print("PTR-MEMORY-TESTS-PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
