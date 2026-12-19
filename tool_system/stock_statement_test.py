#!/usr/bin/env python3
"""A question is not a statement of what somebody has.

stock_statement feeds the stock bridge, which WRITES a fact. It used to
match any sentence starting "i have"/"there are", so "I have 3 boxes with
12 apples each and give away 7, how many are left" was stored as
left = "3 boxes ...", and a probability question after a full stop was
stored as likely = "...". Only a short declarative phrase may state a level.

Run: python3 tool_system/stock_statement_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from core_py.shared import stock_statement  # noqa: E402

FAIL = 0


def gate(name, cond, detail=""):
    global FAIL
    print("%-62s %s %s" % (name, "PASS" if cond else "FAIL", detail))
    if not cond:
        FAIL += 1


# A question that merely starts like a statement must not be stored.
for q in ["I have 3 boxes with 12 apples each and give away 7, "
          "how many apples are left",
          "There are 3 red balls and 2 blue. I draw one without looking. "
          "Is red more likely",
          "i have 5 apples, what can i make",
          "i have 2 cats and my sister has 3 dogs",
          "there are 4 doors which one should i open"]:
    gate("question is not a stock statement: %r" % q[:40],
         stock_statement(q) is None, stock_statement(q))

# The declarative bridge still works.
for text, want in [("remember that i have two litres of milk",
                   ("milk", "two litres")),
                   ("there are six eggs", ("eggs", "six")),
                   ("I have 2 cats", ("cats", "2")),
                   ("i've got 3 bottles", ("bottles", "3"))]:
    gate("statement kept: %r" % text, stock_statement(text) == want,
         stock_statement(text))

print("\n%s: %d" % ("STOCK-STATEMENT-DONE" if not FAIL
                   else "STOCK-STATEMENT-FAIL", FAIL))
sys.exit(1 if FAIL else 0)
