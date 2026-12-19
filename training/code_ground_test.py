#!/usr/bin/env python3
"""code_ground_test: the code lane's copy gate, on inputs the arm gets wrong.

The interesting cases are not clean sentences: a dropped space glues a keyword
to its neighbour (``ledgerfrom``, ``frompkg/reader.rs``, ``handlerto``), a
dropped byte leaves the path one edit from the file that exists, and the arm's
proposal carries a fluent wrong value from its training prior. Every expected
value here is asserted by hand, so the suite is an oracle for the gate rather
than a snapshot of its output.

No checkpoint, no GPU, no torch. Run:
  python3 training/code_ground_test.py
Exit 0 = all cases pass.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from code_ground import (ground_proposal, proposal_kind, repair, source_kind,  # noqa: E402
                         source_slots, unglue, words)

VOCAB = {"src/roles.py", "pkg/reader.rs", "docs/architecture.md",
         "tests/test_policy.py", "reader", "policy", "ledger", "users",
         "reviews", "zone", "audit"}

CASES = [
    # (model proposal, user source, kind override, expected)
    # glued keywords: a dropped space must not lose the slot
    ("explain pkg/reader.rs",
     "scaffold ledgerfrom tests/test_policy.py renaming handler to policy",
     "scaffold",
     "scaffold ledger from tests/test_policy.py renaming handler to policy"),
    ("explain pkg/reader.rs", "generate wire frompkg/reader.rs", "generate",
     "generate wire from pkg/reader.rs"),
    ("explain pkg/reader.rs",
     "scaffold ledger from src/roles.pyrenaming users to audit", "scaffold",
     "scaffold ledger from src/roles.py renaming users to audit"),
    ("explain pkg/reader.rs",
     "scaffold ledger from src/roles.py renaming users tto audit", "scaffold",
     "scaffold ledger from src/roles.py renaming users to audit"),
    # a doubled byte on the keyword itself
    ("explain pkg/reader.rs", "generate reader ffrom pkg/reader.rs", "generate",
     "generate reader from pkg/reader.rs"),
    # the arm's prior is wrong; the source wins
    ("scaffold reviews_app from internal/ddl.go renaming handler to reviews",
     "scaffold ledger from tests/test_policy.py renaming handler to policy",
     "scaffold",
     "scaffold ledger from tests/test_policy.py renaming handler to policy"),
    # a typo in the user's path is resolved against the repo vocabulary
    ("review pkg/reader.rs", "review tests/test_olicy.py", "review",
     "review tests/test_policy.py"),
    # no path in the source: keep the model's value, never invent one
    ("explain pkg/reader.rs", "explain the concept", "explain",
     "explain pkg/reader.rs"),
]

FAIL = 0


def check(name, got, want):
    global FAIL
    if got != want:
        FAIL += 1
        print("FAIL %s\n  got  %r\n  want %r" % (name, got, want))


def main():
    check("kind review", source_kind("can you check tests/test_policy.py"), "review")
    check("kind scaffold", source_kind("hey bootstrap ledger from src/roles.py"), "scaffold")
    check("kind generate", source_kind("stamp reader from pkg/reader.rs"), "generate")
    check("kind explain", source_kind("walk me through src/roles.py"), "explain")
    check("kind outline", source_kind("map out app/server.py"), "outline")
    check("kind none", source_kind("add milk to my shopping list"), None)
    check("unglue", unglue(words("ledgerfrom src/roles.pyrenaming users tto audit")),
          ["ledger", "from", "src/roles.py", "renaming", "users", "to", "audit"])
    slots = source_slots("scaffold ledgerfrom tests/test_policy.py renaming handler to policy")
    check("slots name", slots["name"], "ledger")
    check("slots path", slots["path"], "tests/test_policy.py")
    check("slots rename_from", slots["rename_from"], "handler")
    check("slots rename_to", slots["rename_to"], "policy")
    check("repair exact", repair("src/roles.py", VOCAB), "src/roles.py")
    check("repair typo", repair("tests/test_olicy.py", VOCAB), "tests/test_policy.py")
    check("repair no match", repair("src/rolse.py", VOCAB), "src/roles.py")
    check("repair far", repair("completely_different_name", VOCAB),
          "completely_different_name")
    got = "scaffold reviews_app from internal/ddl.go renaming handler to reviews"
    src = "hey scaffold ledgerfrom tests/test_policy.py renaming handler to policy"
    check("proposal kind", proposal_kind(got), "scaffold")
    check("ground", ground_proposal(got, src, kind=source_kind(src), vocab=VOCAB),
          "scaffold ledger from tests/test_policy.py renaming handler to policy")
    check("fallback path",
          ground_proposal("explain pkg/reader.rs", "explain the concept",
                          kind="explain"), "explain pkg/reader.rs")
    for got, src, kind, want in CASES:
        check(src[:40], ground_proposal(got, src, kind=kind, vocab=VOCAB), want)
    if FAIL:
        print("code_ground_test: %d FAIL" % FAIL)
        return 1
    print("code_ground_test: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
