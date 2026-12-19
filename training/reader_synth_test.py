"""Contract tests for the synthetic memory-QA generator.

Run: python3 training/reader_synth_test.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_synth as S  # noqa: E402

FAILED = []


def gate(name, condition, detail=""):
    if condition:
        print("ok %s" % name)
    else:
        FAILED.append(name)
        print("FAIL %s %s" % (name, detail))


def test_generation_is_deterministic():
    a = S.generate(30)
    b = S.generate(30)
    gate("same seed, same cases", a == b)
    gate("a different count is a prefix", S.generate(10) == a[:10])


def test_cases_are_well_formed():
    cases = S.generate(60)
    for case in cases:
        gate("case has a question %s" % case["case_id"], bool(case["question"]))
        gate("case has an answer %s" % case["case_id"],
             bool(str(case["answer"])))
        gate("case has one positive %s" % case["case_id"],
             sum(1 for c in case["candidates"] if c["label"] == 1) == 1)
        gate("first candidate is the positive %s" % case["case_id"],
             case["candidates"][0]["label"] == 1)
        gate("every negative has a kind %s" % case["case_id"],
             all(c.get("kind") for c in case["candidates"]))
        gate("sessions are dated %s" % case["case_id"],
             all(s.get("date") for s in case["sessions"]))
        gate("turns have a speaker %s" % case["case_id"],
             all(t.get("speaker") in ("user", "assistant")
                 for s in case["sessions"] for t in s["turns"]))


def test_groups_keep_metadata_parallel():
    rows = S.groups(S.generate(40))
    gate("groups are non-empty", bool(rows))
    for row in rows:
        n = len(row["docs"])
        gate("dates parallel %s" % row["case_id"], len(row["doc_dates"]) == n)
        gate("speakers parallel %s" % row["case_id"], len(row["speakers"]) == n)
        gate("kinds parallel %s" % row["case_id"], len(row["kinds"]) == n)
        gate("labels parallel %s" % row["case_id"], len(row["labels"]) == n)
        gate("positive first %s" % row["case_id"], row["labels"][0] == 1.0)


def test_candidates_are_hard():
    """Every non-distractor negative must share content with the positive."""
    from reader_features import tokenize
    shared = hard = 0
    for case in S.generate(80):
        positive = set(tokenize(case["candidates"][0]["text"]))
        for candidate in case["candidates"][1:]:
            if candidate["kind"] == "distractor":
                continue
            hard += 1
            if positive & set(tokenize(candidate["text"])):
                shared += 1
    gate("hard negatives share the positive's words", hard > 0
         and shared / hard > 0.95, (shared, hard))


def test_date_arithmetic_round_trips():
    for date in ("2021-01-01", "2023-02-28", "2024-03-01", "2020-12-31"):
        for days in (0, 1, -1, 365, 500, -400):
            gate("round trip %s %d" % (date, days),
                 S._add_days(S._add_days(date, days), -days) == date)


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("%d failed" % len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
