#!/usr/bin/env python3
"""Synthetic gates for the plan-execute-verify layer.

Every archive here is invented: the tests exercise the planner's grammar, the
IR contract, each executor op and each verifier rejection on fixed turns with
no organ round trip and no benchmark data.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))

from organ.consumer import consumer_plan as P  # noqa: E402
from organ.consumer import consumer_plan_exec as PE  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        fails += 1


def _err(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def span(fname, date, text):
    return ("### %s (text) [session: %s]\n%s" % (fname, date, text), fname)


CAT = span("s000.md", "2024-03-10",
           "## User (2024-03-10 09:00)\nI adopted the cat on 2024-02-01.")
DOG = span("s001.md", "2024-04-10",
           "## User (2024-04-10 09:00)\nI adopted the dog on 2024-03-01.")
BIKE = span("s002.md", "2024-05-01",
            "## User (2024-05-01 09:00)\nI bought the bike on 2024-04-01.")
CAR = span("s003.md", "2024-05-02",
           "## User (2024-05-02 09:00)\nI bought the car on 2024-04-15.")
COFFEE = span("s004.md", "2024-05-03",
              "## User (2024-05-03 09:00)\nI spent $40 on coffee.\n"
              "## User (2024-05-04 09:00)\nI spent $15 on coffee.")
TEA = span("s005.md", "2024-05-05",
           "## User (2024-05-05 09:00)\nI spent $10 on tea.")
CONCERTS = span("s006.md", "2024-05-06",
                "## User (2024-05-06 09:00)\nI attended a concert by the sea.\n"
                "## User (2024-05-07 09:00)\nI attended a jazz concert downtown.")
NUMBERS = span("s007.md", "2024-05-08",
               "## User (2024-05-08 09:00)\nThe widgets cost 10 dollars each.\n"
               "## User (2024-05-09 09:00)\nThe gadgets cost 20 dollars each.")
BY_KEY = {"cat": CAT, "dog": DOG, "bike": BIKE, "car": CAR, "coffee": COFFEE,
          "tea": TEA, "concert": CONCERTS, "widget": NUMBERS,
          "gadget": NUMBERS}


def retrieve(query, k):
    q = query.lower()
    for key, sp in BY_KEY.items():
        if key in q:
            return [sp]
    return []


def run_plan(q, ret=retrieve, qdate=(2026, 12, 18)):
    doc = P.plan_question(q, qdate)
    if not doc:
        return None, None, None
    ex = PE.execute_question(doc, ret)
    return doc, ex, PE.verify_plan(doc, ex)


# ---------------------------------------------------------------- IR contract
good = [P.make_step("g1", "lookup", {"query": "cat", "want": "date"}),
        P.make_step("g2", "interval", {"a": "$g1", "b": "$g1", "unit": "day"},
                    ["g1"])]
gate("valid IR has no errors", P.validate_plan(good) == [])
gate("unknown op is rejected",
     any("unknown op" in e for e in P.validate_plan(
         [{"id": "g1", "op": "teleport", "args": {}, "depends_on": []}])))
gate("duplicate id is rejected",
     any("duplicate" in e for e in P.validate_plan([good[0], good[0]])))
gate("forward dependency is rejected",
     any("earlier" in e for e in P.validate_plan(
         [P.make_step("g1", "count", {"in": "$g2"}, ["g2"]),
          P.make_step("g2", "lookup", {"query": "x"})])))
gate("make_step refuses an unknown op",
     _err(lambda: P.make_step("g1", "nope")))

# -------------------------------------------------------------------- planner
doc, _ex, _v = run_plan("How many days between when I adopted the cat and "
                       "when I adopted the dog?")
gate("interval plan is a 3-step DAG", doc and [s["op"] for s in doc["plan"]]
     == ["lookup", "lookup", "interval"])
gate("interval unit is the question's unit",
     doc and doc["plan"][-1]["args"]["unit"] == "day")
doc, _ex, _v = run_plan("Which did I buy first, the bike or the car?")
gate("order plan names both alternatives",
     doc and doc["plan"][-1]["args"]["a_label"] == "bike"
     and doc["plan"][-1]["args"]["b_label"] == "car")
doc, _ex, _v = run_plan("How much more did I spend on coffee than on tea?")
gate("difference plan sums both operands",
     doc and [s["op"] for s in doc["plan"]]
     == ["lookup", "lookup", "sum", "sum", "diff"])
doc, _ex, _v = run_plan("How many concerts did I attend?")
gate("count plan enumerates then counts",
     doc and [s["op"] for s in doc["plan"]] == ["lookup", "count"])
doc, _ex, _v = run_plan("What is my current bike?")
gate("latest plan looks up then takes the latest",
     doc and [s["op"] for s in doc["plan"]] == ["lookup", "latest"])
gate("a non-question has no plan",
     P.plan_question("Hello there", (2026, 12, 18)) is None)
gate("a teaching statement is not planned",
     P.plan_question("remember that my current cpu is several years old",
                     (2026, 12, 18)) is None)
gate("an interrogative without '?' is still a question",
     P.is_question("how many concerts did I attend")
     and P.plan_question("how many concerts did I attend", (2026, 12, 18))
     is not None)

# ------------------------------------------------------------------- executor
doc, ex, v = run_plan("How many days between when I adopted the cat and "
                     "when I adopted the dog?")
gate("interval executes to 29 days", ex and ex["steps"]["g3"]["value"]
     == "29 days", ex and ex["steps"]["g3"])
gate("interval verifies", v and v["ok"], v)
gate("every step has a trace entry with evidence ids",
     ex and all(t["evidence"] for t in ex["trace"][:2])
     and len(ex["trace"]) == 3)
gate("ledger keeps both sessions", ex and len(
     {e["session"] for e in ex["ledger"]}) == 2)

doc, ex, v = run_plan("Which did I buy first, the bike or the car?")
gate("order executes to the earlier alternative",
     ex and ex["steps"]["g3"]["value"] == "bike", ex and ex["steps"]["g3"])
gate("order verifies", v and v["ok"], v)

doc, ex, v = run_plan("How much more did I spend on coffee than on tea?")
gate("difference executes to $45", ex and ex["steps"]["g5"]["value"] == "$45",
     ex and ex["steps"]["g5"])
gate("difference verifies", v and v["ok"], v)

doc, ex, v = run_plan("How many concerts did I attend?")
gate("an unstated count is refused, not guessed",
     ex and ex["steps"]["g2"]["status"] == "missing" and not v["ok"],
     ex and ex["steps"]["g2"])

PLANTS = span("s008.md", "2024-06-01",
              "## User (2024-06-01 09:00)\nI planted 8 plants for tomatoes "
              "and cucumbers.")
doc, ex, v = P.plan_question("How many plants did I initially plant?",
                            (2026, 12, 18)), None, None
ex = PE.execute_question(doc, lambda q, k: [PLANTS])
v = PE.verify_plan(doc, ex)
gate("a stated count is used", ex["steps"]["g2"]["value"] == "8",
     ex["steps"]["g2"])
gate("stated count verifies", v["ok"], v)

# ops directly, on records with no retrieval at all
st = PE._State(lambda q, k: [], (2024, 6, 1))


def op(name, args):
    step = P.make_step("g1", name, {})
    return getattr(PE, "_op_" + name)(args, st, step)


res = op("latest", {"in": [{"value": "old", "date": "2024-01-01"},
                           {"value": "new", "date": "2024-03-01"}]})
gate("latest picks the newest dated record", res["value"] == "new", res)
res = op("earliest", {"in": [{"value": "old", "date": "2024-01-01"},
                             {"value": "new", "date": "2024-03-01"}]})
gate("earliest picks the oldest dated record", res["value"] == "old", res)
res = op("filter_date", {"in": [{"value": "a", "date": "2024-01-01"},
                                {"value": "b", "date": "2024-03-01"}],
                         "lo": "2024-02-01", "hi": "2024-12-31"})
gate("filter_date keeps only the window",
     [r["value"] for r in res["value"]] == ["b"], res)
res = op("avg", {"in": [{"value": 10.0}, {"value": 20.0}]})
gate("avg is the mean", res["value"] == "15", res)
res = op("list", {"in": [{"value": "x"}, {"value": "y"}, {"value": "x"}]})
gate("list dedupes and joins", res["value"] == "x; y", res)

# ------------------------------------------------------------ temporal units
st.q = "How many weeks between the two events?"
doc = P.plan_question("How many weeks between when I adopted the cat and "
                      "when I adopted the dog?", (2026, 12, 18))
ex = PE.execute_question(doc, retrieve)
gate("interval speaks in the asked unit (weeks)",
     ex["steps"]["g3"]["value"].endswith("weeks"),
     ex["steps"]["g3"]["value"])

# ------------------------------------------------------------------- verifier
doc = P.plan_question("How many days between when I adopted the cat and "
                      "when I adopted the dog?", (2026, 12, 18))
ex = PE.execute_question(doc, retrieve)
bad = dict(ex)
bad["steps"] = dict(ex["steps"])
bad["steps"]["g1"] = dict(ex["steps"]["g1"],
                         value=[{"value": "1999-01-01", "kind": "date",
                                 "date": "1999-01-01", "evidence": ["g1#0"]}])
v = PE.verify_plan(doc, bad)
gate("ungrounded date record is rejected", not v["grounded"] and not v["ok"], v)

# ago with an event after the question date: the arithmetic is impossible
AGO = span("s008.md", "2027-01-01",
           "## User (2027-01-01 09:00)\nI ran the marathon on 2027-01-01.")
doc = P.plan_question("How many days ago did I run the marathon?",
                      (2026, 12, 18))
ex = PE.execute_plan(doc["plan"], lambda q, k: [AGO], qdate=doc["qdate"],
                    question=doc["question"])
v = PE.verify_plan(doc, ex)
gate("ago interval after the question date is rejected",
     not v["date_ok"] and not v["ok"], v)

# two different dates for one operand: ambiguous, so order must refuse
AMB = span("s009.md", "2024-05-01",
           "## User (2024-05-01 09:00)\nI bought the bike on 2024-04-01.\n"
           "## User (2024-04-02 09:00)\nI bought the bike on 2024-03-01.")
doc = P.plan_question("Which did I buy first, the bike or the car?",
                      (2026, 12, 18))


def amb_retrieve(q, k):
    return [AMB] if "bike" in q.lower() else [CAR]


ex = PE.execute_plan(doc["plan"], amb_retrieve, qdate=doc["qdate"],
                    question=doc["question"])
v = PE.verify_plan(doc, ex)
gate("ambiguous operand is a conflict, not a pick",
     ex["steps"]["g3"]["status"] == "conflict" and not v["ok"], v)

# truncated enumeration: exactly k spans every time means "there may be more"
BIG = [span("s%03d.md" % i, "2024-01-01",
            "## User (2024-01-01 09:00)\nI attended concert number %d." % i)
       for i in range(60)]
doc = P.plan_question("How many concerts did I attend?", (2026, 12, 18))
ex = PE.execute_plan(doc["plan"], lambda q, k: BIG[:k], qdate=doc["qdate"],
                    question=doc["question"])
v = PE.verify_plan(doc, ex)
gate("incomplete enumeration is rejected", not v["consistent"] and not v["ok"],
     v)

# missing operand: nothing retrieved -> the plan abstains at that subgoal
doc = P.plan_question("How many days between when I adopted the cat and "
                      "when I adopted the dog?", (2026, 12, 18))
ex = PE.execute_plan(doc["plan"], lambda q, k: [], qdate=doc["qdate"],
                    question=doc["question"])
v = PE.verify_plan(doc, ex)
gate("missing subgoal operand rejects the whole answer",
     ex["steps"]["g1"]["status"] == "missing" and not v["ok"], v)

# unit check: an interval in days cannot answer a months question
doc = P.plan_question("How many months between when I adopted the cat and "
                      "when I adopted the dog?", (2026, 12, 18))
ex = PE.execute_question(doc, retrieve)
final = ex["steps"][ex["answer"]]
fake = dict(ex)
fake["steps"] = dict(ex["steps"])
fake["steps"][ex["answer"]] = dict(final, value="29 days")
v = PE.verify_plan(doc, fake)
gate("unit mismatch is rejected", not v["unit_ok"] and not v["ok"], v)

# --------------------------------------------------------------- integration
gate("no organ context means no planned answer",
     PE.answer_planned("How many days between when I adopted the cat and "
                      "when I adopted the dog?", None, {}) is None)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
