"""Parity and contract tests for reader_features.py.

The Rust module `organ-rs/src/reader_features.rs` is the serving authority;
this file is what the trainer reads. Both sides read
`reader_feature_fixtures.json`, so a change to a bucket function on one side
alone fails the other. Run with `python3 -m pytest training/reader_features_test.py`
or directly (`python3 training/reader_features_test.py`).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import reader_features as F  # noqa: E402

FAILED = []


def gate(name, condition, detail=""):
    if condition:
        print("ok %s" % name)
    else:
        FAILED.append(name)
        print("FAIL %s %s" % (name, detail))


def test_fixtures_match_the_rust_side():
    fixtures = F.load_fixtures()
    gate("fixtures are present", len(fixtures) >= 20, len(fixtures))
    for case in fixtures:
        got = F.feature_buckets(case["question"], case["doc"],
                                case.get("question_date"),
                                case.get("doc_date"),
                                case.get("speaker"))
        gate("fixture %s" % case["name"], got == case["buckets"],
             (got, case["buckets"]))


def test_bucket_counts_sum_to_the_contract():
    gate("bucket counts", sum(F.FEATURE_BUCKETS) == F.FEATURE_TOTAL)
    gate("six features", len(F.FEATURE_NAMES) == len(F.FEATURE_BUCKETS) == 6)


def test_dates_parse_round_trip_and_order():
    gate("parse", F.parse_date("2023-04-10") == (2023, 4, 10))
    gate("short parts", F.parse_date("2023-4-1") == (2023, 4, 1))
    gate("embedded", F.find_date("Session s1 - 2023/04/10 (Mon) 23:07")
         == (2023, 4, 10))
    gate("no date", F.find_date("no date here") is None)
    a, b = F.days_from_civil((2023, 4, 10)), F.days_from_civil((2023, 4, 3))
    gate("seven days", a - b == 7)
    gate("leap year", F.days_from_civil((2024, 3, 1))
         - F.days_from_civil((2024, 2, 28)) == 2)


def test_date_bucket_orders_distance_and_future():
    same = F.date_bucket("q", "d", "2023-04-10", "2023-04-10")
    week = F.date_bucket("q", "d", "2023-04-10", "2023-04-05")
    year = F.date_bucket("q", "d", "2023-04-10", "2022-04-10")
    future = F.date_bucket("q", "d", "2023-04-10", "2023-05-10")
    gate("same day is closer than a week", same < week, (same, week))
    gate("a week is closer than a year", week < year, (week, year))
    gate("future has its own bucket", future == 6)
    gate("unknown stays unknown", F.date_bucket("q", "d") == 0)
    gate("metadata but no parsable date", F.date_bucket(
        "q", "d", "not a date", None) == 8)


def test_speaker_reads_metadata_or_headings():
    gate("user target", F.speaker_target("what did I say about the car?") == 1)
    gate("assistant target", F.speaker_target("what did you recommend?") == 2)
    gate("no target", F.speaker_target("where is the tide clock?") == 0)
    gate("heading user", F.doc_speaker("### User: 2023-04-10\nhello") == 1)
    gate("heading assistant", F.doc_speaker("### Assistant: 2023-04-10\nhi") == 2)
    gate("metadata wins", F.doc_speaker("### User: x", "Assistant") == 2)
    gate("match", F.speaker_bucket("what did I say?", "### User: x", None) == 1)
    gate("mismatch", F.speaker_bucket("what did I say?", "### Assistant: x",
                                      None) == 2)


def test_qtype_covers_the_shapes():
    cases = {"when did I move?": 0, "how many books?": 1, "who called?": 2,
             "where is the key?": 3, "which do I prefer?": 4,
             "did I buy it?": 5, "how long was the trip?": 6,
             "tell me about the trip": 7}
    for question, want in cases.items():
        gate("qtype %r" % question, F.qtype(question) == want,
             (F.qtype(question), want))
    gate("date support", F.qtype_supported(0, "on 2023-04-10 I moved") is True)
    gate("number support", F.qtype_supported(1, "it cost 40") is True)
    gate("number unsupported", F.qtype_supported(1, "it cost nothing") is False)
    gate("unsupported shifts by eight",
         F.qtype_bucket("how many books?", "no digits here") == 8 + 1)


def test_unit_separates_dimensions():
    gate("money answers money",
         F.unit_bucket("how much did it cost?", "it cost $40") == 1)
    gate("money cannot answer days",
         F.unit_bucket("how many days was the trip?", "it cost $40") == 3)
    gate("time is compatible",
         F.unit_bucket("how many weeks?", "14 days") == 2)
    gate("asked unit, doc has only a number",
         F.unit_bucket("how many weeks?", "there were 14") == 4)
    gate("no asked unit, doc has one",
         F.unit_bucket("what happened?", "it took 3 days") == 5)


def test_validity_prefers_current_and_flags_mixed():
    gate("current", F.validity_bucket("where now?", "I currently live here") == 1)
    gate("past", F.validity_bucket("where?", "I used to live there") == 2)
    gate("update", F.validity_bucket("where?", "I moved to X") == 3)
    gate("mixed", F.validity_bucket(
        "where?", "I used to live there but I currently live here") == 5)


def test_coverage_counts_content_words():
    gate("all content words", F.coverage_bucket(
        "what is the tide clock setting?", "the tide clock setting is high") == 4)
    gate("exact phrase", F.coverage_bucket("tide clock",
                                          "the tide clock shows it") == 5)
    gate("none", F.coverage_bucket("what is the tide clock setting?",
                                  "turn the compost heap") == 0)


def test_heuristic_is_deterministic_and_bounded():
    case = ("when did I move to Montevideo?",
            "### User: 2022-01-03\nI moved to Montevideo in January")
    a = F.heuristic_score(case[0], case[1], "2023-04-10", "2022-01-03", "User")
    b = F.heuristic_score(case[0], case[1], "2023-04-10", "2022-01-03", "User")
    gate("heuristic deterministic", a == b)
    gate("heuristic finite", a == a and abs(a) < 100, a)
    texts = ["", "hello", "2023-04-10 $40 3 weeks User: I said",
             "when did I pay 40 dollars? use the km and kg values"]
    for q in texts:
        for d in texts:
            buckets = F.feature_buckets(q, d)
            gate("bucket range %r %r" % (q[:12], d[:12]),
                 all(0 <= b < n for b, n in zip(buckets, F.FEATURE_BUCKETS)),
                 buckets)


def main():
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("%d failed" % len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
