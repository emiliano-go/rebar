"""Tests for the deterministic answer verifier.

Run: python3 tool_system/reader_verifier_test.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_verifier as V  # noqa: E402

FAILED = []


def gate(name, condition, detail=""):
    if condition:
        print("ok %s" % name)
    else:
        FAILED.append(name)
        print("FAIL %s %s" % (name, detail))


EVIDENCE = [
    {"text": "### User: 2023-01-10\nMy rent is $800 a month.",
     "date": "2023-01-10", "speaker": "user"},
    {"text": "### User: 2023-08-02\nActually my rent went up: it is now $950 a month.",
     "date": "2023-08-02", "speaker": "user"},
    {"text": "### User: 2023-03-05\nI moved to Montevideo in March.",
     "date": "2023-03-05", "speaker": "user"},
]


def test_parsers():
    gate("tokens", V.tokens("Hello, World!") == ["hello", "world"])
    gate("numbers", V.numbers("it cost $1,200 and 3 kg")
         == [(1200.0, "1,200"), (3.0, "3")])
    gate("dates", V.dates("on 2023/04/10 and 2024-01-02")
         == [(2023, 4, 10), (2024, 1, 2)])
    gate("days", V.days_from_civil((2023, 4, 10))
         - V.days_from_civil((2023, 4, 3)) == 7)
    gate("qtype date", V.qtype("When did I move?") == 0)
    gate("qtype number", V.qtype("How many books?") == 1)
    gate("qtype duration", V.qtype("How long was the trip?") == 6)
    gate("qtype yes/no", V.qtype("Did I buy the car?") == 5)
    gate("unit money", "money" in V.unit_dims("it cost $40"))
    gate("unit time", "time" in V.unit_dims("14 days"))


def test_groundedness():
    good = V.check_groundedness("rent is 950", V.as_evidence(EVIDENCE))
    gate("grounded answer passes", good.ok, good.detail)
    bad = V.check_groundedness("the rent is $1234", V.as_evidence(EVIDENCE))
    gate("invented number fails", not bad.ok, bad.detail)
    partial = V.check_groundedness("rent went up to 950", V.as_evidence(EVIDENCE))
    gate("partial wording passes", partial.ok, partial.detail)


def test_operand():
    evidence = V.as_evidence([{"text": "3 apples at $4 each"}])
    gate("sum is recomputable", V.check_operand("12 dollars", evidence).ok)
    gate("difference is recomputable", V.check_operand("1", evidence).ok)
    gate("invented operand fails", not V.check_operand("99", evidence).ok)


def test_type():
    gate("date answers when", V.check_type("When did I move?", "2023-03-05").ok)
    gate("date cannot answer how many days",
         not V.check_type("How many days between the move and now?",
                          "2023-03-05").ok)
    gate("number answers how many",
         V.check_type("How many books?", "three books, 3").ok)
    gate("yes/no answers did", V.check_type("Did I buy it?", "no").ok)
    gate("money answers how much", V.check_type("How much was it?", "$40").ok)


def test_unit():
    gate("money answers money", V.check_unit("How much did it cost?", "$40").ok)
    gate("money cannot answer days",
         not V.check_unit("How many days was the trip?", "$40").ok)
    gate("time is compatible", V.check_unit("How many weeks?", "14 days").ok)


def test_date():
    gate("future date fails",
         not V.check_date("What happened?", "2024-01-01",
                          "2023-06-01", V.as_evidence(EVIDENCE)).ok)
    gate("date for duration fails",
         not V.check_date("How many days between?", "2023-01-10").ok)
    gate("in-range date passes",
         V.check_date("What happened?", "2023-03-05", "2023-06-01",
                      V.as_evidence(EVIDENCE)).ok)


def test_conflict_and_supersession():
    evidence = V.as_evidence(EVIDENCE)
    conflict = V.check_conflict(evidence, "What is my rent?", "$950")
    gate("newest version is not a conflict", conflict.ok, conflict.detail)
    stale = V.check_conflict(evidence, "What is my rent?", "$800")
    gate("older version conflicts", not stale.ok, stale.detail)
    super_ok = V.check_supersession(evidence, "What is my rent?", "$950")
    gate("latest is not superseded", super_ok.ok, super_ok.detail)
    super_bad = V.check_supersession(evidence, "What is my rent?", "$800")
    gate("older is superseded", not super_bad.ok, super_bad.detail)


def test_verdicts():
    evidence = V.as_evidence(EVIDENCE)
    good = V.verify_answer("What is my rent now?", "950", evidence,
                           question_date="2023-09-01")
    gate("supported answer is accepted", good.decision == "answer", good.to_json())
    invented = V.verify_answer("What is my rent now?", "the rent is $4321",
                               evidence, question_date="2023-09-01",
                               policy="strict")
    gate("invented answer abstains", invented.decision == "abstain",
         invented.to_json())
    retried = V.verify_answer("What is my rent now?", "800",
                              evidence, question_date="2023-09-01",
                              candidates=["950"], policy="strict")
    gate("superseded answer retries to the latest", retried.decision == "retry",
         retried.to_json())
    gate("retry carries the candidate", retried.answer == "950", retried.answer)
    no_evidence = V.verify_answer("What is my rent?", "800", [],
                                 policy="strict")
    gate("no evidence abstains", no_evidence.decision == "abstain",
         no_evidence.to_json())
    # The shipped default is the one rule that changed nothing correct in the
    # full-500 replay: a single hard failure is observed, not acted on.
    conservative = V.verify_answer("What is my rent now?", "the rent is $4321",
                                   evidence, question_date="2023-09-01")
    gate("conservative policy observes a single failure",
         conservative.decision == "answer", conservative.to_json())
    both = V.verify_answer("Did I buy it?", "2023-03-05", [],
                           question_date="2023-09-01")
    gate("conservative policy acts when all three fail",
         both.decision == "abstain", both.to_json())


def test_calibration():
    samples = [{"confidence": 0.95, "correct": True},
               {"confidence": 0.94, "correct": True},
               {"confidence": 0.8, "correct": True},
               {"confidence": 0.7, "correct": False},
               {"confidence": 0.6, "correct": False},
               {"confidence": 0.5, "correct": True}]
    got = V.calibrate(samples, target_precision=0.9)
    gate("threshold keeps precision", got["precision"] >= 0.9, got)
    gate("threshold has coverage", got["coverage"] > 0, got)
    gate("bins are a reliability curve", len(got["bins"]) >= 2, got["bins"])


def test_result_integration():
    result = {"value": "800", "evidence": EVIDENCE,
              "fused_answer": {"candidates": [
                  {"value": "950", "score": 0.4},
                  {"value": "2023-03-05", "score": 0.3}]}}
    verdict = V.verify_result(result, "What is my rent now?",
                              question_date="2023-09-01")
    gate("result gets a verifier record", "verifier" in result, result)
    gate("result retry rewrites the value",
         verdict.decision != "retry" or result["value"] == verdict.answer,
         (verdict.decision, result["value"]))
    abstain = {"value": "the rent is $4321", "evidence": EVIDENCE}
    V.verify_result(abstain, "What is my rent now?", question_date="2023-09-01",
                   policy="strict")
    gate("abstain clears the value", abstain["value"] == "", abstain)
    gate("abstain marks the status", abstain["status"] == "abstain", abstain)


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("%d failed" % len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
