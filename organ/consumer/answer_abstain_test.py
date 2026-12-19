#!/usr/bin/env python3
"""Gates for the honest-abstention rules around the code-navigation organ.

A failed organ and an absent symbol are both refusals, never an unrelated
file: these gates pin the three outcomes of `_answer_doc` (organ error,
absent symbol, present symbol) and the routing guard that runs before the
episodic path, with no archive and no subprocess.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import consumer_answer as A  # noqa: E402
from organ.consumer import consumer_extract as E  # noqa: E402
from organ.consumer.rust_organ import OrganError  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        fails += 1


class FakeRust:
    def __init__(self, fd=None, present=True, error=None):
        self._fd = fd
        self._present = present
        self._error = error

    def find_definition(self, name):
        if self._error is not None:
            raise self._error
        return self._fd

    def has_terms(self, text):
        return self._present


SPANS = [("### near.py (text)\nneighbour words", "near.py")]
DOC = b"### near.py (text)\nneighbour words"


def answer_doc(rust):
    old = A.ranked_spans
    A.ranked_spans = lambda topic, L, ctx: list(SPANS)
    try:
        return A._answer_doc("which file implements `wanted_symbol`", None,
                             {"rust": rust, "rust_filemap": {},
                              "spans": [(0, len(DOC), "near.py")],
                              "doc": DOC})
    finally:
        A.ranked_spans = old


r = answer_doc(FakeRust(error=OrganError("organ panic: range end out of range")))
gate("an organ failure abstains by name",
     r[0] == "abstain" and "organ error" in str(r[1])
     and "range end out of range" in str(r[1]), r)
gate("an organ failure never answers a neighbour", r[2] is None, r)

r = answer_doc(FakeRust(fd=None, present=False))
gate("an absent symbol abstains", r[0] == "abstain" and r[2] is None, r)
gate("the absent abstention names the symbol", "wanted_symbol" in str(r[1]), r)

r = answer_doc(FakeRust(fd={"doc_id": "d", "text": "def wanted_symbol(): ..."},
                        present=True))
gate("a defined symbol still answers",
     r[0] == "answer" and r[1] == "d", r)

r = answer_doc(FakeRust(fd=None, present=True))
gate("a present-but-not-def/class symbol keeps the old path",
     r[0] == "answer" and r[1] == "near.py", r)

# ---------------------------------------------------------------- routing
ctx_absent = {"rust": FakeRust(present=False)}
gate("routing refuses an absent symbol before the episodic path",
     E.absent_code_symbol(
         "which file implements `wanted_symbol_capability_probe`",
         ctx_absent) == "wanted_symbol_capability_probe")
gate("a present symbol is not refused",
     E.absent_code_symbol("which file implements `wanted_symbol`",
                          {"rust": FakeRust(present=True)}) is None)
gate("an ordinary question is not refused",
     E.absent_code_symbol("which file talks about the config",
                          ctx_absent) is None)
gate("an unquoted token in an ordinary question is not refused",
     E.absent_code_symbol("what file has the sql_query setting",
                          ctx_absent) is None)
gate("a quoted symbol without a definition verb is still a symbol question",
     E.absent_code_symbol("which file has `wanted_symbol`",
                          ctx_absent) == "wanted_symbol")
gate("no organ means no refusal",
     E.absent_code_symbol("which file implements `wanted_symbol`", {}) is None)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
