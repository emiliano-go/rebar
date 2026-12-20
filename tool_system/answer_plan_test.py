#!/usr/bin/env python3
"""Answer-plan policy: typed recomputation, cleaning and abstention.

What must hold before the planner may change a product answer:

  * it never invents a value: without a confidently matched dated event it
    keeps the consumer's answer untouched;
  * a two-event temporal question is recomputed from the entries that match
    each event phrase, in the unit the question asked, with integer
    formatting (``6 months``, never ``6.0 months``);
  * a relative question ("how many weeks ago did I...") is recomputed
    against the question date, not the wall clock;
  * an answer that is only the question again is refused;
  * the archive wrapper (a turn header, a citation tail) is removed from an
    answer and nothing else is;
  * the trace is bounded JSON with the asked shape, the checks and the
    candidate, and the same inputs give the same plan.

Run: python3 answer_plan_test.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ["REBAR_TOTEM"] = "0"

from organ import answer_plan as AP  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %-58s %s" % ("PASS" if cond else "FAIL", name, str(note)[:110]))
    if not cond:
        fails += 1


class FakeLedger:
    def __init__(self, entries):
        self.entries = entries


def entry(date, subject, predicate="", value="", valid_from=""):
    return {"date": date, "valid_from": valid_from or date,
            "subject": subject, "predicate": predicate, "value": value}


# -- asking ---------------------------------------------------------------
gate("a count question is a count",
     AP.asked("How many model kits have I bought?").kind == "count")
gate("a duration question keeps its unit",
     AP.asked("How many days passed between the two events?").unit == "days")
gate("a where question is a place",
     AP.asked("Where did I attend the concert?").kind == "place")
gate("a when question is a time",
     AP.asked("When did I start the course?").kind == "time")
gate("a preference question is not a count",
     AP.asked("What kind of coffee do I prefer?").kind == "preference")
gate("an unshaped question stays generic",
     AP.asked("Tell me about the trip").kind == "generic")

# -- two named events -----------------------------------------------------
pair = AP.event_phrases(
    "How many days passed between the day I replaced my spark plugs and "
    "the day I attended the Turbocharged Tuesdays event?")
gate("between A and B gives two event phrases",
     pair is not None and "spark plugs" in pair[0]
     and "Turbocharged Tuesdays" in pair[1], pair)
pair = AP.event_phrases(
    "How many days before I bought the iPhone did I attend the Holiday "
    "Market?")
gate("before B did I A gives the two events",
     pair is not None and "Holiday Market" in pair[0]
     and "iPhone" in pair[1], pair)
gate("a one-event question has no event pair",
     AP.event_phrases("How many days ago did I visit the museum?") is None)

# -- cleaning -------------------------------------------------------------
wrapped = ("## 04 User (2023/04/10 (Mon) 14:47)\n\nI bought a bike.\n"
           "From: s000.md > Session answer_1 - 2023/04/10 > 04 User")
gate("the archive wrapper is removed",
     AP._clean(wrapped) == "I bought a bike.", AP._clean(wrapped))
gate("an answer's own words are kept",
     AP._clean("Kansas City Masterpiece BBQ") == "Kansas City Masterpiece BBQ")

# -- interval recomputation ----------------------------------------------
led = FakeLedger([
    entry("2023-02-14", "spark plugs", "replaced"),
    entry("2023-03-15", "Turbocharged Tuesdays event", "attended"),
    entry("2023-03-01", "unrelated lunch", "ate", "pizza"),
])
q = ("How many days passed between the day I replaced my spark plugs and "
     "the day I attended the Turbocharged Tuesdays event?")
plan = AP.compose(q, "14 days", ledger=led)
gate("an interval is recomputed from the two events",
     plan.value == "29 days" and plan.status == "replace", plan.value)
gate("the recomputation is traced",
     plan.trace.get("detail", {}).get("a") == "2023-02-14"
     and plan.trace.get("detail", {}).get("b") == "2023-03-15", plan.trace)

# integer formatting: 6 months, never 6.0 months
led2 = FakeLedger([
    entry("2022-01-10", "undergraduate degree", "completed"),
    entry("2022-07-10", "graduate degree", "completed"),
])
plan = AP.compose(
    "How many months passed between the completion of my undergraduate "
    "degree and my graduate degree?", "5 months", ledger=led2)
gate("a whole number is rendered as an integer",
     plan.value == "6 months", plan.value)

# a question with no matching entry keeps the answer
plan = AP.compose("How many days between the zoo and the museum?",
                  "3 days", ledger=FakeLedger([
                      entry("2023-01-01", "unrelated", "thing")]))
gate("no confident match keeps the answer",
     plan.value == "3 days" and plan.status == "keep", plan)

# -- relative ago ---------------------------------------------------------
led3 = FakeLedger([entry("2023-05-19", "friends and family sale", "attended")])
plan = AP.compose("How many weeks ago did I attend the friends and family "
                  "sale?", "3 weeks ago", ledger=led3,
                  base_date="2023-06-02")
gate("ago is recomputed against the question date",
     plan.value == "2 weeks", plan.value)
gate("ago without a base date keeps the answer",
     AP.compose("How many weeks ago did I attend the friends and family "
                "sale?", "3 weeks ago", ledger=led3).value == "3 weeks ago")

# a rounded recomputation is not a contradiction
led4 = FakeLedger([
    entry("2021-06-01", "Seattle International Film Festival", "attended"),
    entry("2021-10-02", "today", "asked"),
])
plan = AP.compose("How many months ago did I attend the Seattle "
                  "International Film Festival?", "4 months ago",
                  ledger=led4, base_date="2021-10-02")
gate("a rounding difference keeps the answer",
     plan.value == "4 months ago", plan.value)
gate("the near match is traced", "recompute:near" in plan.checks,
     plan.checks)

# -- abstention -----------------------------------------------------------
plan = AP.compose("What is my cat's name?", "What is my cat's name?")
gate("an answer that repeats the question is refused",
     plan.status == "abstain" and plan.value == "", plan)
plan = AP.compose("What is my cat's name?", "Luna")
gate("a real answer is kept", plan.status == "keep" and plan.value == "Luna")

# -- grounding ------------------------------------------------------------
plan = AP.compose("How many pages was the novel?",
                  "The novel had 416 pages.", span_text="It had 416 pages.")
gate("a number stated by the evidence is grounded",
     "grounded" in plan.checks, plan.checks)
plan = AP.compose("How many pages was the novel?",
                  "The novel had 999 pages.", span_text="It had 416 pages.")
gate("a number absent from the evidence is traced",
     any(c.startswith("ungrounded-number") for c in plan.checks),
     plan.checks)

# -- determinism and bounds ----------------------------------------------
a = AP.compose(q, "14 days", ledger=led)
b = AP.compose(q, "14 days", ledger=led)
gate("the same inputs give the same plan", a == b)
gate("the trace is bounded JSON",
     len(json.dumps(a.trace)) < 2000 and json.loads(json.dumps(a.trace)))

print("ANSWER-PLAN-%s (%d failed)" % ("OK" if not fails else "FAIL", fails))
sys.exit(1 if fails else 0)
