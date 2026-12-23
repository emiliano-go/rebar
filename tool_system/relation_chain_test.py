#!/usr/bin/env python3
"""Relation-chain resolver: hop following and latest-statement supersession.

The failure this pins: a multi-hop question ("the spouse of the author of X")
was answered from one retrieved sentence - the first hop - because a single
span establishes one relation. The resolver walks the hops over the archive
text and a later statement of the same relation must supersede an earlier one.

Run: python3 tool_system/relation_chain_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import relation_chain as RC  # noqa: E402

fail = 0


def check(name, got, want):
    global fail
    if got != want:
        fail += 1
        print("FAIL %-58s got %r want %r" % (name, got, want))
    else:
        print("ok   %-58s %r" % (name, got))


ARCHIVE = """
Here is a list of facts:
0. Charles Darwin is married to Emma Darwin.
1. The author of Our Mutual Friend is Charles Dickens.
2. Emma Darwin is a citizen of England.
3. Amala Paul is a citizen of Belgium.
4. The author of Our Mutual Friend is Charles Darwin.
5. Charles Darwin is married to Amala Paul.
"""

check("a two-hop chain follows both relations",
      RC.chain_answer(
          "What is the country of citizenship of the spouse of the author "
          "of Our Mutual Friend?", ARCHIVE), "Belgium")
check("the latest statement of a relation supersedes the earlier one",
      RC.chain_answer("Who is the spouse of Charles Darwin?", ARCHIVE),
      "Amala Paul")
check("a one-hop relation resolves",
      RC.chain_answer("What is the citizenship of Amala Paul?", ARCHIVE),
      "Belgium")
check("an unknown anchor has no answer",
      RC.chain_answer("Who is the author of a book not in the archive?",
                      ARCHIVE), None)
check("a question with no chain is left alone",
      RC.chain_answer("Hello, how are you?", ARCHIVE), None)
check("the anchor is the last 'of' segment, not the first",
      RC._segments("What is the country of citizenship of the spouse of the "
                   "author of Our Mutual Friend?"),
      ("Our Mutual Friend", ["author", "spouse", "citizenship"]))
check("an entity value is accepted", RC.entity_like("Charles Darwin"), True)
check("a sentence scrap is not an entity",
      RC.entity_like("just as epic as the first four!)"), False)
check("a lowercase fragment is not an entity",
      RC.entity_like("onths. That's impressive!"), False)
check("the resolver can be switched off",
      (lambda old: (os.environ.__setitem__("REBAR_CHAIN", "0"),
                    RC.enabled(),
                    os.environ.__setitem__("REBAR_CHAIN", old))[1])(
          os.environ.get("REBAR_CHAIN", "1")), False)

EMBEDDED = """
Here is a list of facts:
0. Steve Sax is associated with the sport of baseball.
1. association football was created in the country of England.
2. Steve Sax is associated with the sport of association football.
3. association football was created in the country of Italy.
"""

check("a relation embedded before the anchor is walked first",
      RC.chain_answer("Which country is the birthplace of the sport "
                      "associated with Steve Sax?", EMBEDDED), "Italy")

IGOR = """
Here is a list of facts:
0. Igor of Kiev is married to Olga of Kiev.
1. Olga of Kiev died in the city of Rodez.
"""

check("a multiword anchor keeps its internal 'of'",
      RC.chain_answer("In which location did the spouse of Igor of Kiev "
                      "pass away?", IGOR), "Rodez")

print("RELATION-CHAIN %s" % ("PASS" if not fail else "FAIL (%d)" % fail))
sys.exit(1 if fail else 0)
