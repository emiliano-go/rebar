#!/usr/bin/env python3
"""Tests for the LongMemEval evidence probe (no pipeline, no archive).

The probe's numbers are only as good as its bookkeeping: a session id of 0 is
a real session, a heading ordinal is not a haystack turn index, and a gold
answer is compared the way the harness's EM compares it. Each of those is a
pure function, so it is tested here instead of by re-running 500 cases.

Run: python3 lme_evidence_probe_test.py
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")

import lme_evidence_probe as P  # noqa: E402


def _case(qid="q1", sessions=None, answer="2 weeks"):
    return {"question_id": qid, "question_type": "temporal-reasoning",
            "answer": answer, "question": "how many weeks ago?",
            "haystack_sessions": sessions or [
                [{"role": "user", "content": "I ran the 10k",
                  "has_answer": True},
                 {"role": "assistant", "content": "Great pace!"}],
                [{"role": "user", "content": "unrelated"},
                 {"role": "assistant", "content": "ok"}],
            ]}


def _trace_row(doc="s000", section="S > 00 User (d)", excerpt="I ran the 10k"):
    return {"archive": "/w/qa_0000/organ", "query": "how many weeks ago?",
            "k": 20, "budget": 32768, "intent": "ranked_spans",
            "evidence": [{"doc_id": doc, "section": section,
                          "excerpt": excerpt, "truncated": False}],
            "dropped": 0, "conflicts": 0}


def test_subseq_is_a_word_subsequence():
    assert P._subseq("10k", "I ran the 10k yesterday")
    assert P._subseq("", "anything")
    assert not P._subseq("10k", "I ran the 10 kilometre race")


def test_session_zero_is_a_session():
    # 0 is falsy: the old `a or b` mapping silently dropped the first session
    assert P._session_of("s000") == 0
    assert P._session_of("s012") == 12
    assert P._session_of("no session here") is None


def test_ordinal_of_a_transcript_heading():
    assert P._ordinal_of("Session x - 2023/04/10 > 04 User (2023/04/10)") == 4
    assert P._ordinal_of("Session x - 2023/04/10") is None


def test_turn_ordinals_skip_empty_turns_like_the_writer():
    turns = [{"content": "a"}, {"content": "  "}, {"content": "b"}]
    assert P._turn_ordinals(turns) == {0: 0, 2: 1}


def test_analyse_pairs_evidence_with_its_heading_ordinal():
    q = _case()
    row = {"index": 0, "em": 0, "f1": 0.5, "status": "done", "reason": None,
           "pred": "2 weeks", "fusion": {}}
    got = P.analyse(q, row, [_trace_row()])
    assert got["session_recall"] == 1.0
    assert got["turn_recall"] == 1.0
    assert got["n_evidence_turns"] == 1
    assert got["gold_norm"] == 0


def test_analyse_ignores_teaching_calls():
    q = _case()
    row = {"index": 0, "em": 0, "f1": 0.0, "status": "done", "reason": None,
           "pred": "", "fusion": {}}
    teach = _trace_row()
    teach["query"] = "remember that my preference is that you"
    got = P.analyse(q, row, [teach])
    assert got["session_recall"] == 0.0


def test_bucket_joins_on_qid_and_keeps_the_harness_rule():
    rows = [{"qid": "q1", "session_recall": 1.0, "turn_recall": 1.0,
             "gold_norm": 1.0, "top1_in_evidence": 1, "em": 1},
            {"qid": "q2", "session_recall": 0.0, "turn_recall": 0.0,
             "gold_norm": 0.0, "top1_in_evidence": 0, "em": 0}]
    report = [{"qid": "q1", "abst": False, "em": 1, "pred": "x", "gold": "x"},
              {"qid": "q2", "abst": False, "em": 0, "pred": "y", "gold": "x",
               "f1": 0.0},
              # not probed: contributes nothing
              {"qid": "q3", "abst": False, "em": 1, "pred": "z", "gold": "z"}]
    got = P.bucket(rows, report, [_case("q1"), _case("q2"), _case("q3")])
    assert got["correct"]["n"] == 1 and got["correct"]["em"] == 1.0
    assert got["no_overlap"]["n"] == 1 and got["no_overlap"]["session_recall"] == 0.0


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   %s" % name)
            except AssertionError as exc:
                fails += 1
                print("FAIL %s: %s" % (name, exc))
    print("%d failed" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
