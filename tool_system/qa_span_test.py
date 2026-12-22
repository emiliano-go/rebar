"""Minimal-span extractive answer mode: grounded spans or abstention."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))
sys.path.insert(0, os.path.join(ROOT, "organ"))
# the span finalizer reads the typed extractor, whose text helpers load the
# language pack from model/
sys.path.insert(0, os.path.join(ROOT, "model"))

from consumer_span import minimal_span  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:160]))
    if not ok:
        fails += 1


body = ("**p.txt**\n\nSouthern California, often abbreviated SoCal, "
        "is a geographic and cultural region.")
gate("abbreviation question returns the short form",
     minimal_span("What is Southern California often abbreviated as?",
                  body) == "SoCal")
gate("body commentary without an abbreviation question abstains",
     minimal_span("Where is the center of economic activity?", body) is None)

gate("term-for question returns the defining subject",
     minimal_span(
         "What is the term for a mathematical model that represents a "
         "computing machine?",
         "**p.txt**\n\nA Turing machine is a mathematical model of a "
         "general computing machine.") == "A Turing machine")

gate("population question returns the number",
     minimal_span(
         "What is the population of Los Angeles?",
         "**p.txt**\n\nThe population of Los Angeles is 3,792,621.") ==
     "3,792,621")

gate("named answer must share a question content word",
     minimal_span(
         "What is the name given to the input string of a computational "
         "problem?",
         "**p.txt**\n\nThe input string for a computational problem is "
         "called the problem instance.") == "problem instance")
gate("a rejected subject mismatch abstains instead of copying the span",
     minimal_span(
         "What is the name given to the input string of a computational "
         "solution?",
         "**p.txt**\n\nThe input string for a computational problem is "
         "called the problem instance.") is None)

gate("where-role question returns the role value",
     minimal_span("Where was Ralph earl of?",
                  "**p.txt**\n\nRalph was earl of Hereford in 1050.") ==
     "Hereford")

gate("unmatched question shape abstains",
     minimal_span("What is France a region of?",
                  "**p.txt**\n\nThe Normans gave their name to Normandy.") is
     None)

gate("word-meaning question returns the stated meaning",
     minimal_span(
         "What was the original meaning of the word Norman?",
         '**p.txt**\n\nThe name Normans comes from Old Norse to mean '
         '"Norseman, Viking".') == "Norseman, Viking")
gate("example question returns the listed examples when the type matches",
     minimal_span(
         "What is an example of an NP-intermediate problem?",
         "**p.txt**\n\nThe graph isomorphism problem and the discrete "
         "logarithm problem are examples of problems believed to be "
         "NP-intermediate.") ==
     "graph isomorphism problem and the discrete logarithm problem")
gate("a negated example question abstains",
     minimal_span(
         "What is not an example of an NP-intermediate problem?",
         "**p.txt**\n\nGraph isomorphism and discrete logarithm are examples "
         "of problems believed to be NP-intermediate.") is None)
gate("county-list question returns the list category",
     minimal_span(
         "What are Los Angeles, Orange and San Diego?",
         "**p.txt**\n\nIts counties of Los Angeles, Orange, and San Diego "
         "are the most populous in the state.") == "counties")
gate("where question returns the place when the sentence names the subject",
     minimal_span(
         "Where are Jersey and Guernsey?",
         "**p.txt**\n\nThe legal systems of Jersey and Guernsey survive "
         "in the Channel Islands.") == "Channel Islands")

print("QA-SPAN-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
