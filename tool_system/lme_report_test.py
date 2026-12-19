#!/usr/bin/env python3
"""Gates for lme_report: determinism flips, comparison gate, buckets, ceilings.

Every fixture is synthetic: no LongMemEval data, no organ binary and no tool
server, so this suite runs everywhere.  The failure it pins: a report that
compares two runs by their averages only, so a per-type regression or a
flipping abstention hides inside an unchanged headline.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lme_report as R  # noqa: E402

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


def _row(qid, **kw):
    row = {"qid": qid, "base_qid": qid.split("::")[0], "type": "multi-session",
           "abst": False, "gold": "g", "status": "done", "reason": None,
           "tool": "docs", "pred": "x", "em": 0, "f1": 0.0, "em_alt": 0,
           "f1_alt": 0.0, "ok": 0, "correct": 0, "contains_gold": 0,
           "invented_numbers": [], "latency_s": 1.0, "rss_kb": 100,
           "seed": 0, "repeat": 0, "variant": "baseline",
           "judge_label": None, "judge_error": None}
    row.update(kw)
    return row


def _report(rows, **summary):
    s = {"split": "all", "seed": 0, "variants": ["baseline"], "requested": len(rows)}
    s.update(summary)
    return {"summary": s, "rows": rows}


def unit_row_key():
    gate("the row key includes the repeat",
         R.row_key(_row("q", seed=2, repeat=1)) == ("q", 2, 1),
         R.row_key(_row("q", seed=2, repeat=1)))
    gate("rows_of accepts a bare list", R.rows_of([_row("q")])[0]["qid"] == "q")


def unit_digest():
    a = [{"question_id": "b", "answer": "2"}, {"question_id": "a", "answer": "1"}]
    b = list(reversed(a))
    gate("dataset digest is order independent",
         R.dataset_digest(a) == R.dataset_digest(b))
    c = [{"question_id": "a", "answer": "different"}, {"question_id": "b", "answer": "2"}]
    gate("dataset digest changes with a gold answer",
         R.dataset_digest(a) != R.dataset_digest(c))


def unit_determinism():
    r1 = [_row("a", em=1), _row("b", em=0, status="abstain", pred=""),
          _row("c", em=0)]
    d = R.determinism([r1, [dict(r) for r in r1]])
    gate("identical repeats are stable", d["stable"] is True, d)
    gate("identical repeats have no EM flips", d["flips"]["em"]["n"] == 0)
    gate("identical repeats have zero metric spread",
         d["metric_spread"]["em"]["spread"] == 0)

    r2 = [dict(r) for r in r1]
    r2[1]["status"] = "done"
    r2[1]["pred"] = "guess"
    r2[1]["correct"] = 1
    d = R.determinism([r1, r2])
    gate("an abstention flip is unstable", d["stable"] is False, d)
    gate("the flipping qid is named as an example",
         d["flips"]["status_abstain"]["qids"] == ["b"], d["flips"])
    gate("the flip is counted per type",
         d["by_type"]["multi-session"]["abstain_flips"] == 1, d["by_type"])
    gate("a prediction flip counts as an answered flip",
         d["flips"]["answered"]["n"] == 1, d["flips"])
    gate("the metric spread is bounded by one case",
         abs(d["metric_spread"]["correct"]["spread"] - 1 / 3) < 1e-9,
         d["metric_spread"])

    d = R.determinism([r1, r1[:2]])
    gate("missing rows are reported, not counted as agreement",
         d["n_common"] == 2 and d["n_missing"][0] == 1, d)


def unit_determinism_from_report():
    rows = [_row("a", repeat=0), _row("a", repeat=1)]
    d = R.determinism_from_report(_report(rows))
    gate("the determinism section is read from repeated rows",
         d is not None and d["runs"] == 2, d)
    gate("a single-repeat report has no determinism section",
         R.determinism_from_report(_report(rows[:1])) is None)


def unit_compare():
    a = _report([_row("a", em=1, correct=1), _row("b", em=0),
                 _row("c", em=0, abst=True)])
    b = _report([_row("a", em=1, correct=1), _row("b", em=1, correct=1),
                 _row("c", em=0, abst=True)])
    c = R.compare(a, b)
    gate("overall EM delta is measured", abs(c["overall"]["delta_em"] - 0.5) < 1e-9,
         c["overall"])
    gate("EM gained is a gain not a loss", c["flips"]["em"]["gained"] == 1
         and c["flips"]["em"]["lost"] == 0, c["flips"])
    gate("the gain is attributed to its type",
         c["per_type"]["multi-session"]["delta_em"] > 0, c["per_type"])
    gate("identical metadata compares as compatible", c["compatible"] is True,
         c["compatibility"])
    d = _report([_row("a", em=1)], split="heldout")
    c2 = R.compare(a, d)
    gate("a different split is not comparable", c2["compatible"] is False,
         c2["compatibility"])


def unit_gate():
    a = _report([_row("a", em=1), _row("b", em=1)])
    b = _report([_row("a", em=1), _row("b", em=1)])
    c = R.compare(a, b)
    gate("an unchanged run passes the gate", R.gate(c)["pass"] is True,
         R.gate(c))
    c = R.compare(a, _report([_row("a", em=1), _row("b", em=0)]))
    g = R.gate(c)
    gate("a 50% EM drop fails the gate", g["pass"] is False, g)
    gate("the failure names the metric", any("EM dropped" in r for r in g["reasons"]),
         g["reasons"])
    g = R.gate(c, max_em_drop=0.6)
    gate("a wider tolerance passes", g["pass"] is True, g)
    noise = {"noise": {"em": 0.9, "correct": 0.9}}
    c_noisy = R.compare(a, _report([_row("a", em=1), _row("b", em=0)]),
                        noise=noise)
    g = R.gate(c_noisy, noise_factor=1.0, max_em_drop=0.01)
    gate("the measured noise widens the budget",
         g["tolerance"]["em"] == 0.9 and g["pass"] is True, g)
    g = R.gate(c, max_type_em_drop=0.0)
    gate("a per-type budget can be stricter", g["pass"] is False
         and any("multi-session" in r for r in g["reasons"]), g)
    incompat = R.compare(a, _report([_row("a", em=1)], split="heldout"))
    gate("the gate refuses incomparable runs",
         R.gate(incompat)["pass"] is False, R.gate(incompat))


def unit_clusters():
    rows = [
        _row("ok", em=1, correct=1, contains_gold=1),
        _row("abs-ok", abst=True, ok=1, status="abstain", pred=""),
        _row("abs-missed", abst=True, ok=0, status="done", pred="guess"),
        _row("no-pred-gold-present", pred="", status="abstain"),
        _row("no-pred-gold-absent", pred="", status="abstain"),
        _row("alt", pred="g", em_alt=1),
        _row("contains", pred="g x", contains_gold=1),
        _row("invented", pred="42", invented_numbers=["42"]),
        _row("partial", pred="g x", f1=0.5),
        _row("none", pred="z"),
        _row("boom", status="error", error="RuntimeError: x"),
    ]
    cases = [{"question_id": "no-pred-gold-present",
              "haystack_sessions": [[{"role": "user", "content": "the answer is g"}]]},
             {"question_id": "no-pred-gold-absent",
              "haystack_sessions": [[{"role": "user", "content": "nothing"}]]}]
    c = R.cluster_errors(rows, cases)
    b = c["buckets"]
    gate("correct rows are not failures", "correct" in b and "abstention_ok" in b,
         list(b))
    gate("the evidence-present abstention has its own bucket",
         b["abstained_gold_present"]["n"] == 1, b)
    gate("the evidence-absent abstention has its own bucket",
         b["abstained_gold_absent"]["n"] == 1, b)
    gate("a declared-alt-only answer is its own bucket",
         b["declared_alt_only"]["n"] == 1, b)
    gate("contains-gold-but-not-EM is its own bucket",
         b["gold_in_pred_not_em"]["n"] == 1, b)
    gate("an invented number is its own bucket", b["invented_number"]["n"] == 1)
    gate("a missed abstention is its own bucket",
         b["abstention_missed"]["n"] == 1)
    gate("an error is its own bucket", b["error"]["n"] == 1)
    gate("n_failed excludes correct rows and correct refusals",
         c["n_failed"] == 9, c["n_failed"])
    gate("bucket shares are over failures",
         abs(sum(c["share_of_failures"].values()) - 1.0) < 1e-9,
         c["share_of_failures"])


def unit_headroom():
    rows = [
        _row("a", em=0, judge_label=True),
        _row("b", em=0, contains_gold=1),
        _row("c", em=0, em_alt=1),
        _row("d", em=0, pred="", status="abstain"),
        _row("e", em=1, judge_label=True),
    ]
    cases = [{"question_id": "d", "haystack_sessions": [[{"role": "user",
              "content": "the answer is g"}]]}]
    h = R.headroom(rows, cases)
    gate("judge headroom counts judge-yes-but-EM-0", h["judge_yes_em_no"] == 1, h)
    gate("grader headroom is a union, not a sum",
         h["achievable"]["grader_union"] == 3, h)
    gate("evidence headroom is the evidence-present abstention",
         h["evidence_present_abstained"] == 1, h)
    gate("the union counts each case once",
         h["achievable"]["any_union"] == 4, h)
    gate("headroom never exceeds the answerable rows",
         h["achievable"]["any_union"] <= h["n_answerable"], h)
    gate("headroom reports EM and judge accuracy beside it",
         h["em"] == 0.2 and h["judge_acc"] == 1.0, h)


def unit_attribution():
    def case(qid, turns, qtype="multi-session", question="Where is it?"):
        return {"question_id": qid, "question_type": qtype,
                "question": question, "answer": "May",
                "question_date": "2023/06/01 (Thu) 10:00",
                "haystack_session_ids": ["s0"],
                "haystack_dates": ["2023/05/01 (Mon) 09:00"],
                "haystack_sessions": [[{"role": "user", "content": t,
                                        "has_answer": True} for t in turns]]}
    rows = [
        _row("ok", em=1, correct=1, pred="May"),
        _row("alt", em_alt=1, pred="May"),
        # the evidence turn is in the retrieved text, the answer is not
        _row("read", pred="April",
             result={"evidence": [{"text": "the red bike was bought in May"}],
                     "source": "s000.md"}),
        # the archive holds the evidence but retrieval returned nothing
        _row("miss", pred="April", result={}),
        # a preference question with its evidence retrieved
        _row("pref", type="single-session-preference", pred="a generic tip",
             result={"evidence": [{"text": "the red bike was bought in May"}],
                     "source": "s000.md"}),
        # an unanswerable question that was answered anyway
        _row("x_abs", abst=True, ok=0, pred="a guess"),
    ]
    cases = [case("read", ["the red bike was bought in May"]),
             case("miss", ["the red bike was bought in May"]),
             case("pref", ["the red bike was bought in May"],
                  qtype="single-session-preference",
                  question="Which bike should I get serviced?")]
    a = R.attribute(rows, cases)
    by = {r["qid"]: r for r in a["per_case"]}
    gate("an exact answer is the correct bucket", by["ok"]["bucket"]
         == "correct")
    gate("declared alternate gold is grader headroom", by["alt"]["bucket"]
         == "grader_normalization" and by["alt"]["oracle_local"])
    gate("evidence retrieved but misread is a reader loss",
         by["read"]["bucket"] == "evidence_assembly"
         and by["read"]["evidence_all"] and by["read"]["oracle_local"], by["read"])
    gate("archive evidence never retrieved is a retrieval loss",
         by["miss"]["bucket"] == "retrieval" and by["miss"]["oracle_ladder"]
         == "retrieval", by["miss"])
    gate("a preference question keeps its own bucket",
         by["pref"]["bucket"] == "preference", by["pref"])
    gate("an answered abstention question is an abstention miss",
         by["x_abs"]["bucket"] == "abstention_missed"
         and by["x_abs"]["oracle_ladder"] == "abstention", by["x_abs"])
    gate("every case carries the decomposition fields",
         all({"type", "question_date", "gold_format", "answer_source",
              "evidence_turns", "invented_numbers", "flags"} <= set(r)
             for r in a["per_case"]))
    gate("headroom is counted per case, never twice",
         a["headline"]["ladder_oracle_fix"] == 4
         and a["headline"]["remaining"] == 0, a["headline"])
    gate("abstention misses are reported beside EM headroom",
         a["headline"]["abstention_fix"] == 1, a["headline"])


def unit_meta():
    rep = _report([_row("a")], run_meta={"dataset_sha256": "d",
                                        "split": "heldout", "repeat": 2})
    m = R.run_meta(rep)
    gate("run_meta prefers the explicit metadata", m["split"] == "heldout"
         and m["repeat"] == 2, m)
    gate("run_meta hashes the selection",
         len(m["qids_sha256"]) == 64, m)


def main():
    print("lme_report unit gates")
    unit_row_key()
    unit_digest()
    unit_determinism()
    unit_determinism_from_report()
    unit_compare()
    unit_gate()
    unit_clusters()
    unit_headroom()
    unit_attribution()
    unit_meta()
    print("LME-REPORT-TEST-DONE %d pass, %d fail" % (len(PASSES), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
