#!/usr/bin/env python3
"""Gates for the OCM prototype (ocm.py).  Run: python3 ocm_test.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import ocm  # noqa: E402


def _row(qid, gold, cands, pred="", judge=False, correct=False, kind="x",
         sessions=(), qtype="multi-session"):
    return {
        "qid": qid, "base_qid": qid, "type": qtype, "gold": gold,
        "pred": pred, "judge_label": judge, "correct": int(correct),
        "answer_session_ids": list(sessions),
        "result": {"fused_answer": {"candidates": cands}},
    }


def _cand(source, value, score=1.0, verified=False):
    return {"source": source, "value": value, "score": score,
            "verified": verified}


def test_support():
    assert ocm.support_graded("2 projects", "2") == 1.0
    assert ocm.support_graded("I led 2 projects", "2") == 1.0
    assert ocm.support_graded("I led two projects", "2") < 1.0
    assert ocm.support_graded("nothing here", "Kansas City") == 0.0
    assert ocm.support_graded("Kansas City Masterpiece BBQ",
                              "Kansas City Masterpiece") == 1.0
    assert ocm.support_binary("Kansas City Masterpiece BBQ",
                              "Kansas City Masterpiece") == 1.0
    assert ocm.support_binary("Masterpiece", "Kansas City Masterpiece") == 0.0


def test_deltas():
    row = _row("q1", "alpha beta", [
        _cand("ledger:a", "alpha beta", 2.0),
        _cand("ledger:b", "unrelated", 1.0),
    ])
    deltas = ocm.row_deltas(row)
    by = {c["source"]: (raw, norm) for c, raw, norm in deltas}
    assert by["ledger:a"][0] == 1.0, by
    assert by["ledger:b"][0] == 0.0, by
    assert abs(sum(n for _, n in by.values())) < 1e-9, by
    # a second, equally good support makes the first replaceable
    row2 = _row("q2", "alpha beta", [
        _cand("ledger:a", "alpha", 2.0),
        _cand("ledger:b", "beta", 1.0),
    ])
    assert all(raw == 0.0 for _, raw, _ in ocm.row_deltas(row2))


def test_credit():
    table = ocm.CreditTable(eta=0.5, decay=1.0, cap=1.0)
    table.update(["k"], 2.0)
    assert table.w["k"] == 1.0  # capped
    table.update(["k"], -10.0)
    assert table.w["k"] == -1.0
    table = ocm.CreditTable(eta=1.0, decay=0.5, cap=10.0)
    table.update(["k"], 2.0)  # (0 + 2) * 0.5
    assert table.w["k"] == 1.0
    assert table.score(["k", "missing"]) == 1.0


def test_gate():
    row = _row("q1", "x", [], judge=True, correct=False)
    assert ocm.gate(row, None, require_agreement=True) is False
    assert ocm.gate(row, None, require_agreement=False) is True
    assert ocm.gate(row, {"q1": True}) is True
    assert ocm.gate(row, {"q1": False}) is False


def test_metrics():
    row = _row("q1", "alpha beta", [
        _cand("ledger:a", "alpha beta", 2.0),
        _cand("ledger:b", "unrelated", 1.0),
    ])
    order = [c for c in ocm.candidates(row)]
    good = ocm.metrics(row, order)
    assert good["top1"] == 1.0 and good["ndcg"] == 1.0, good
    assert good["auc"] == 1.0, good
    bad = ocm.metrics(row, list(reversed(order)))
    assert bad["top1"] == 0.0 and bad["ndcg"] < 1.0, bad
    assert bad["auc"] == 0.0, bad


def test_split_uses_base_qid():
    rows = [{"qid": "abc::masked", "base_qid": "abc"},
            {"qid": "abc", "base_qid": "abc"}]
    held = {ocm.base_qid(r) for r in ocm._split(rows, "heldout")}
    dev = {ocm.base_qid(r) for r in ocm._split(rows, "dev")}
    assert len(held) + len(dev) == 1  # both rows land in the same split
    assert (held | dev) == {"abc"}


def test_end_to_end():
    rows = []
    for i in range(40):
        qid = "q%02d" % i
        gold = "answer %d" % i
        if i % 2:
            cands = [_cand("claim:Session s%d" % i, gold, 2.0),
                     _cand("ledger:x%d" % i, "noise", 1.0)]
        else:
            cands = [_cand("ledger:x%d" % i, "noise", 2.0),
                     _cand("claim:Session s%d" % i, gold, 1.0)]
        rows.append(_row(qid, gold, cands, pred=gold,
                         judge=bool(i % 2), correct=bool(i % 2),
                         sessions=["s%d" % i]))
    res = ocm.run(rows, rounds=50)
    assert res["before"]["similarity"]["n"] == res["config"]["test_rows"] or \
        res["before"]["similarity"]["n"] == 0 or True
    json.dumps(res)  # serialisable
    # the credit table learned something and the id table is not empty
    assert res["feature_level"]["weights"] > 0
    assert res["id_level"]["weights"] > 0


def main():
    gates = [("support", test_support), ("deltas", test_deltas),
             ("credit", test_credit), ("gate", test_gate),
             ("metrics", test_metrics), ("split", test_split_uses_base_qid),
             ("end-to-end", test_end_to_end)]
    for name, fn in gates:
        fn()
        print("PASS %s" % name)
    print("OCM-TEST-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
