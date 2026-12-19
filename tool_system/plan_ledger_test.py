#!/usr/bin/env python3
"""Gates for the typed plan evidence ledger and the batched executor.

Synthetic only: every turn is invented, every retrieval is a fixed list.
The tests pin the ledger's identity rule, owner isolation, coverage and
provenance, the serialization migration, and the executor's batch/budget
behaviour - all without an organ round trip or benchmark data.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ", "consumer"))

from organ.consumer import consumer_plan as P  # noqa: E402
from organ.consumer import consumer_plan_exec as PE  # noqa: E402
from organ.consumer import plan_ledger as PL  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:200]))
    if not cond:
        fails += 1


def turn(fname, rank, text, date=(2024, 5, 1), speaker="user"):
    return {"file": fname, "session": "s", "rank": rank, "date": date,
            "speaker": speaker, "text": text}


A1 = turn("a.md", 0, "I adopted the cat on 2024-02-01. The cat food was $20.")
A2 = turn("a.md", 1, "The cat food was $20 again. I adopted the cat on 2024-02-01.")
B1 = turn("b.md", 0, "I adopted the dog on 2024-03-01. The dog leash cost $15.")

# ------------------------------------------------------------- row identity
led = PL.EvidenceLedger()
i1 = led.add("g1", A1, "I adopted the cat on 2024-02-01.", query="cat", kind="date")
i2 = led.add("g1", A1, "I adopted the cat on 2024-02-01.", query="cat again",
             kind="date")
gate("same (subgoal,session,turn,span) merges", i1 == i2 and len(led.rows()) == 1,
     led.rows())
gate("merge keeps support and both queries",
     led.rows()[0]["support"] == 2
     and led.rows()[0]["provenance"]["queries"] == ["cat", "cat again"],
     led.rows()[0]["provenance"])
i3 = led.add("g1", A1, "The cat food was $20.", query="food", kind="money")
gate("a different span is a different row", i3 != i1 and len(led.rows()) == 2)
i4 = led.add("g2", A1, "I adopted the cat on 2024-02-01.", query="cat", kind="date")
gate("a different subgoal keeps its own row", i4 != i1 and len(led.rows()) == 3)
merged = led.merged_rows()
shared = [g for g in merged if len(g["subgoals"]) == 2]
gate("cross-subgoal view groups the shared span", len(shared) == 1
     and sorted(shared[0]["subgoals"]) == ["g1", "g2"], merged)
gate("row carries the turn span", led.rows()[0]["span"] == [0, 32],
     led.rows()[0]["span"])

# ---------------------------------------------------------- owner isolation
alice = PL.EvidenceLedger(owner="alice")
gate("another owner's turn is refused",
     alice.add("g1", dict(B1, owner="bob")) is None
     and alice.stats()["refused"] == 1, alice.stats())
bob = PL.EvidenceLedger(owner="bob")
bob.add("g1", dict(B1, owner="bob"))
try:
    alice.merge(bob)
    cross = False
except ValueError:
    cross = True
gate("ledgers of different owners cannot merge", cross)
alice.add("g1", A1)
alice.merge(PL.EvidenceLedger(owner="alice"))
gate("same-owner merge is allowed", alice.stats()["rows"] >= 1, alice.stats())

# ------------------------------------------------------- coverage/provenance
plan = [P.make_step("g1", "lookup", {"query": "cat", "want": "date"}),
        P.make_step("g2", "lookup", {"query": "dog", "want": "date"}),
        P.make_step("g3", "interval", {"a": "$g1", "b": "$g2", "unit": "day"},
                    ["g1", "g2"])]
led = PL.EvidenceLedger()
led.add("g1", A1, "I adopted the cat on 2024-02-01.")
led.add("g2", B1, "I adopted the dog on 2024-03-01.")
led.complete("g1", True)
led.complete("g2", True)
cov = led.coverage(plan)
gate("operands make the derived step covered",
     all(c["covered"] for c in cov.values()), cov)
led.complete("g2", False)
cov = led.coverage(plan)
gate("an incomplete operand un-covers its dependent",
     not cov["g2"]["covered"] and not cov["g3"]["covered"]
     and cov["g3"]["missing"] == ["g2"], cov["g3"])
prov = led.provenance(plan)
gate("provenance reaches every operand and its rows",
     prov["subgoals"] == ["g3", "g1", "g2"] or set(prov["subgoals"]) == {"g1", "g2", "g3"},
     prov)
gate("provenance lists the evidence ids",
     len(prov["evidence"]) == 2, prov)

# ------------------------------------------------------------ serialization
round_trip = PL.EvidenceLedger.from_dict(led.to_dict())
gate("schema round trip keeps rows and completeness",
     len(round_trip.rows()) == 2 and not round_trip.is_complete("g2")
     and round_trip.is_complete("g1"), round_trip.stats())
legacy = [{"id": "g1#0", "by": "g1", "session": "a.md", "turn": 0,
           "date": "2024-02-01", "speaker": "user", "text": "legacy row"}]
migrated = PL.EvidenceLedger.from_dict(legacy)
gate("legacy evidence list migrates", len(migrated.rows()) == 1
     and migrated.rows()[0]["subgoal"] == "g1", migrated.rows())
try:
    PL.EvidenceLedger.from_dict({"schema": 99, "rows": []})
    future = False
except ValueError:
    future = True
gate("a newer schema is a named error", future)
try:
    PL.EvidenceLedger.from_dict("not a ledger")
    garbage = False
except ValueError:
    garbage = True
gate("garbage is a named error", garbage)

# ------------------------------------------------------- batched execution
CAT = ("### s000.md (text) [session: 2024-03-10]\n"
       "## User (2024-03-10 09:00)\nI adopted the cat on 2024-02-01.")
DOG = ("### s001.md (text) [session: 2024-04-10]\n"
       "## User (2024-04-10 09:00)\nI adopted the dog on 2024-03-01.")


def single(query, k):
    q = query.lower()
    if "cat" in q:
        return [(CAT, "s000.md")]
    if "dog" in q:
        return [(DOG, "s001.md")]
    return []


calls = []


def many(queries, k, scope=None):
    calls.append((tuple(queries), k, scope))
    return [single(q, k) for q in queries]


doc = P.plan_question("How many days between when I adopted the cat and "
                      "when I adopted the dog?", (2026, 12, 18))
plain = PE.execute_question(doc, single)
batched = PE.execute_question(doc, single, retrieve_many=many)
gate("batch is used once for both subqueries", len(calls) == 1
     and len(calls[0][0]) == 2, calls)
gate("batched execution answers the same interval",
     batched["steps"]["g3"]["value"] == plain["steps"]["g3"]["value"],
     (plain["steps"]["g3"]["value"], batched["steps"]["g3"]["value"]))
gate("batch records the round trip it saved", batched["budget"]["batch_calls"] == 1,
     batched["budget"])
gate("batch still verifies", PE.verify_plan(doc, batched)["ok"])
calls.clear()
os.environ["REBAR_CONSUMER_PLAN_BATCH"] = "0"
PE.execute_question(doc, single, retrieve_many=many)
os.environ.pop("REBAR_CONSUMER_PLAN_BATCH")
gate("the batch gate turns batching off", not calls, calls)

# --------------------------------------------------------------- budgets
doc2 = P.plan_question("How much more did I spend on coffee than on tea?",
                       (2026, 12, 18))
COFFEE = ("### s004.md (text) [session: 2024-05-03]\n"
          "## User (2024-05-03 09:00)\nI spent $40 on coffee.")
TEA = ("### s005.md (text) [session: 2024-05-05]\n"
       "## User (2024-05-05 09:00)\nI spent $10 on tea.")


def spend(query, k):
    q = query.lower()
    return ([(COFFEE, "s004.md")] if "coffee" in q
            else ([(TEA, "s005.md")] if "tea" in q else []))


ex = PE.execute_plan(doc2["plan"], spend, qdate=doc2["qdate"],
                     question=doc2["question"], max_lookups=1)
gate("an exhausted lookup budget is a named status",
     ex["steps"]["g2"]["status"] == "budget" and ex["budget"]["exhausted"], ex["steps"]["g2"])
gate("the budget rejection is not an answer", not PE.verify_plan(doc2, ex)["ok"])

# ---------------------------------------------------------------- errors
def broken(query, k):
    raise RuntimeError("organ down")


ex = PE.execute_plan(doc2["plan"], broken, qdate=doc2["qdate"],
                     question=doc2["question"])
gate("a retrieval error is a named status, not an exception",
     ex["steps"]["g1"]["status"] == "error" and ex["budget"]["errors"],
     ex["steps"]["g1"])
gate("an errored plan is rejected", not PE.verify_plan(doc2, ex)["ok"])

# ------------------------------------------------- shared ledger across runs
shared = PL.EvidenceLedger(owner="alice")
ex1 = PE.execute_question(doc, single, ledger=shared)
ex2 = PE.execute_question(P.plan_question("How many concerts did I attend?",
                                         (2026, 12, 18)),
                          lambda q, k: [], ledger=shared)
gate("one ledger can be shared by two executions",
     len({r["session"] for r in ex1["ledger"]}) >= 2
     and ex2["ledger"], (len(ex1["ledger"]), len(ex2["ledger"])))

# ------------------------------------------------------------ answer gate
orig = PE.plan_answer
PE.plan_answer = lambda q, L, ctx, qdate=None: (("answer", "x", ("", "")),
                                               None, None, None)
os.environ["REBAR_LEDGER_ANSWER"] = "0"
gated = PE.answer_planned("q", None, {})
os.environ["REBAR_LEDGER_ANSWER"] = "1"
allowed = PE.answer_planned("q", None, {})
os.environ.pop("REBAR_LEDGER_ANSWER")
PE.plan_answer = orig
gate("REBAR_LEDGER_ANSWER=0 gates the plan answer", gated is None)
gate("the plan answer runs when the gate is on", allowed == ("answer", "x", ("", "")))

# ------------------------------------------------------ aggregate complete
from organ.consumer import consumer_aggregate as A  # noqa: E402

turns = [{"speaker": "user", "date": (2024, 5, 3), "rank": 0,
          "text": "I spent $40 on coffee."},
         {"speaker": "user", "date": (2024, 5, 4), "rank": 1,
          "text": "I spent $15 on coffee."}]
meta = {}
ans = A.aggregate_answer("How much did I spend on coffee?", turns, meta=meta)
gate("aggregate_answer fills the complete flag",
     ans is not None and meta.get("complete") is True, meta)
meta = {}
A.aggregate_answer("How much did I spend on coffee?", turns, meta=meta,
                   complete=False)
gate("a truncated turn set is marked incomplete", meta.get("complete") is False,
     meta)
meta = {}
A.aggregate_answer("Hello there", turns, meta=meta)
gate("a non-aggregate question has no complete answer", meta.get("complete") is False,
     meta)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
