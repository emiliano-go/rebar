#!/usr/bin/env python3
"""Gates for lme_utilization: the coverage x correctness 2x2 and its buckets.

Fixtures are synthetic: no LongMemEval data, no organ binary, no tool server.
The failure pinned here is a report that reads an improved coverage number as
an improved system: covered-but-wrong has to stay visible, per type and as a
headroom count, instead of disappearing into the answerable EM average.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lme_utilization as U  # noqa: E402

FAILS = []
PASSES = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if ok:
        PASSES.append(name)
        return
    FAILS.append(name)
    if detail is not None:
        print("       " + repr(detail)[:400])


def _case(qid, sessions, marked, qtype="multi-session"):
    """A case whose ``marked`` session indices carry one evidence turn."""
    return {
        "question_id": qid, "question_type": qtype,
        "question": "q " + qid, "answer": "gold",
        "haystack_sessions": [
            [{"role": "user", "content": "session %d" % i,
              "has_answer": i in marked}]
            for i in range(sessions)],
        "haystack_dates": ["2023/05/%02d (Sat) 10:00" % (i + 1)
                           for i in range(sessions)],
        "haystack_session_ids": ["sid%d" % i for i in range(sessions)],
    }


def _row(qid, source=None, evidence=None, **kw):
    row = {"qid": qid, "base_qid": qid, "type": "multi-session", "abst": False,
           "gold": "gold", "pred": "wrong", "em": 0, "f1": 0.0, "ok": 0,
           "contains_gold": 0, "status": "done", "reason": None,
           "tool": "docs", "result": {"source": source or [],
                                      "evidence": evidence or []}}
    row.update(kw)
    return row


def unit_covered():
    case = _case("a", 3, {0, 2})
    row = _row("a", source=["s000.md", "s002.md", "s001.md"])
    rec = U.case_record(row, case)
    gate("all gold sessions in the evidence is covered", rec["covered"])
    gate("session recall is exact", rec["session_recall"] == 1.0,
         rec["session_recall"])
    row = _row("a", source=["s000.md"])
    rec = U.case_record(row, case)
    gate("one missing gold session is not covered", not rec["covered"])
    gate("any-gold is still reported", rec["any_gold"])
    gate("recall is the fraction present", abs(rec["session_recall"] - 0.5)
         < 1e-9, rec["session_recall"])


def unit_evidence_rows():
    case = _case("b", 2, {1})
    row = _row("b", source=[],
               evidence=[{"doc_id": "s001", "text": "x"}])
    gate("evidence doc ids count as carried sessions",
         U.case_record(row, case)["covered"])
    row = _row("b", source=["memory > Session answer_1 - 2023/05/01"],
               evidence=[])
    rec = U.case_record(row, case)
    gate("a memory source names no session, so it is not covered",
         not rec["covered"])


def unit_buckets():
    case = _case("c", 1, {0})
    src = ["s000.md"]
    cases = [
        (_row("c", src, pred="", em=0), "covered_empty"),
        (_row("c", src, pred="the gold answer", em=0, contains_gold=1),
         "covered_gold_contained"),
        (_row("c", src, pred="41", gold="42", em=0),
         "covered_number_mismatch"),
        (_row("c", src, pred="gold.", gold="gold", em=0, em_alt=1),
         "covered_grader_alt"),
        (_row("c", src, pred="gold extra", gold="gold", em=0),
         "covered_partial_overlap"),
        (_row("c", src, pred="zzz", gold="gold", em=0),
         "covered_no_overlap"),
        (_row("c", src, pred="gold", em=1), "correct"),
    ]
    for row, want in cases:
        got = U.case_record(row, case)["bucket"]
        gate("bucket %s" % want, got == want, got)
    row = _row("c", [], pred="gold", em=1)
    gate("a correct answer without coverage is flagged, not counted as a win",
         U.case_record(row, case)["bucket"] == "correct_uncovered")


def unit_analyze():
    cases = [_case("a", 2, {0, 1}, "multi-session"),
             _case("b", 2, {0}, "temporal-reasoning"),
             _case("c", 1, {0}, "multi-session")]
    rows = [
        _row("a", ["s000.md", "s001.md"], pred="gold", em=1, f1=1.0,
             type="multi-session"),
        _row("b", ["s000.md"], pred="41", gold="42", type="temporal-reasoning"),
        _row("c", ["s000.md"], pred="", type="multi-session"),
    ]
    got = U.analyze({"rows": rows}, cases)
    o = got["overall"]
    gate("answerable count", o["n"] == 3, o["n"])
    gate("all-gold covered count", o["all_gold"] == 3, o["all_gold"])
    gate("covered accuracy is conditional on coverage",
         abs(o["covered_accuracy"] - 1 / 3) < 1e-9, o["covered_accuracy"])
    gate("EM is over every answerable case",
         abs(o["em"] - 1 / 3) < 1e-9, o["em"])
    gate("per-type split is kept",
         set(got["per_type"]) == {"multi-session", "temporal-reasoning"},
         sorted(got["per_type"]))
    gate("number mismatch is counted as headroom",
         got["headroom"]["number_mismatch"] == 1, got["headroom"])
    gate("empty covered answer is counted",
         got["headroom"]["empty"] == 1, got["headroom"])


def main():
    for fn in (unit_covered, unit_evidence_rows, unit_buckets, unit_analyze):
        print(fn.__name__)
        fn()
    print("\n%d passed, %d failed" % (len(PASSES), len(FAILS)))
    if FAILS:
        print("FAILED: " + ", ".join(FAILS))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
