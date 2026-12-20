#!/usr/bin/env python3
"""Offline PCR measurement over saved LongMemEval rows.

Reads a saved ``qa_bench`` report (real Rebar rows: question, prediction,
EM/F1, local-judge label, cited evidence) and the LongMemEval oracle slice,
rebuilds each case's governed ledger index from the same session documents the
engine ingests, and runs PCR on it:

  * plan validity - did the question compile to a plan whose demands the
    index can serve;
  * insufficiency - which demands are missing and why (the certificate);
  * retrieval quality - do the plan's evidence entries come from the sessions
    that actually carry the answer turns, and how does that compare with the
    sessions the baseline answer cited;
  * calibration - EM / judge rate grouped by certificate verdict, so a gate's
    expected trade (refusals that were wrong vs correct answers lost) is
    visible before it is wired in.

Nothing here feeds gold into PCR: gold is read only after the certificate is
computed, to score it.  The plan compiler and executor see the question and
the ledger, exactly like the engine path.

Run:
  python3 pcr_offline_eval.py --report baseline_500_local.json \
      --out offline_eval_500.json
  python3 pcr_offline_eval.py --report baseline_120_local.json \
      --variant masked --out offline_masked_120.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, REPO)
os.environ.setdefault("REBAR_TOTEM", "0")

import longmemeval_run as L  # noqa: E402
from organ import pcr  # noqa: E402
from organ.consumer.ledger import LedgerIndex  # noqa: E402

SESSION_RE = __import__("re").compile(r"Session\s+([A-Za-z0-9_.:-]+)")


def avg(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def gold_sessions(case):
    """Session ids carrying an answer turn (the oracle slice's evidence)."""
    ids = case.get("haystack_session_ids") or []
    out = set()
    for i, sess in enumerate(case.get("haystack_sessions") or []):
        if any(t.get("has_answer") for t in sess or []):
            if i < len(ids):
                out.add(ids[i])
    if not out:  # oracle slice: answer_session_ids lists every session, so
        # this fallback is only a last resort and is reported as such
        out = set(case.get("answer_session_ids") or [])
    return out


def gold_text(case):
    """The text of the sessions that carry answer turns (measurement only)."""
    parts = []
    for sess in case.get("haystack_sessions") or []:
        if any(t.get("has_answer") for t in sess or []):
            parts.extend(str(t.get("content") or "") for t in sess)
    return " ".join(parts)


def baseline_sessions(row):
    """Sessions the baseline answer cited (evidence sections + source line)."""
    out = set()
    res = row.get("result") or {}
    for ev in res.get("evidence") or []:
        if isinstance(ev, dict):
            for m in SESSION_RE.finditer(str(ev.get("section") or "")):
                out.add(m.group(1))
    for m in SESSION_RE.finditer(str(res.get("source") or "")):
        out.add(m.group(1))
    return out


def pcr_sessions(cert):
    return {e.get("session_id") for e in cert.get("evidence") or []
            if e.get("session_id")}


def prf(gold, got):
    if not gold:
        return None
    hit = len(gold & got)
    return (hit / len(got) if got else 0.0, hit / len(gold), hit)


def build_ledger(case, variant=None):
    q = L.make_variant(case, variant, seed=0) if variant else case
    docs = L.session_docs(q)
    ids = q.get("haystack_session_ids") or []
    led = LedgerIndex()
    led.add_documents([("s%03d.md" % i, text) for i, text in enumerate(docs)])
    return q, led


def evaluate(report, dataset, variant=None, limit=None):
    cases = {q["question_id"]: q for q in dataset}
    rows = [r for r in report.get("rows") or []
            if r.get("variant", "baseline") == "baseline"]
    if limit:
        rows = rows[:limit]
    out_rows = []
    for n, row in enumerate(rows):
        case = cases.get(row.get("base_qid"))
        if case is None:
            continue
        q, led = build_ledger(case, variant)
        plan = pcr.compile_plan(row["question"], row.get("question_date"))
        _, cert = pcr.run_plan(plan, led)
        cert = pcr.judge_answer(cert, row.get("pred") or "")
        gold = gold_sessions(case)
        ps = pcr_sessions(cert)
        bs = baseline_sessions(row)
        gtext = gold_text(case)
        gstems = pcr.content_stems(gtext)
        demands = cert.get("demands") or []
        grounded = []
        for d in demands:
            est = pcr.content_stems(d.get("entity") or "")
            if not est:
                grounded.append(None)
            else:
                grounded.append(bool(est & gstems))
        pcr_prf = prf(gold, ps) if not variant else None
        base_prf = prf(gold, bs) if not variant else None
        out_rows.append({
            "qid": row.get("base_qid"),
            "type": row.get("type"),
            "em": row.get("em"),
            "f1": row.get("f1"),
            "judge": bool(row.get("judge_label")),
            "pred": str(row.get("pred") or "")[:160],
            "gold": str(row.get("gold") or "")[:160],
            "abst": bool(row.get("abst")),
            "fallback": cert.get("fallback"),
            "intent": cert.get("intent"),
            "n_demands": cert.get("n_demands"),
            "valid": cert.get("valid"),
            "n_missing": len(cert.get("missing") or []),
            "missing_reasons": [m.get("reason") for m in
                                cert.get("missing") or []],
            "partial_reasons": [m.get("reason") for m in
                                cert.get("partial") or []],
            "support": (cert.get("answer_support") or {}).get("verdict"),
            "n_evidence": len(cert.get("evidence") or []),
            "pcr_sessions": sorted(ps),
            "base_sessions": sorted(bs),
            "gold_sessions": sorted(gold),
            "pcr_precision": pcr_prf[0] if pcr_prf else None,
            "pcr_recall": pcr_prf[1] if pcr_prf else None,
            "base_precision": base_prf[0] if base_prf else None,
            "base_recall": base_prf[1] if base_prf else None,
            "demands": demands,
            "grounded": grounded,
            "plan_grounded": (None if not grounded else sum(
                1 for g in grounded if g) / max(
                    1, sum(1 for g in grounded if g is not None))),
        })
        if (n + 1) % 50 == 0:
            print("  %d/%d cases" % (n + 1, len(rows)), file=sys.stderr)
    return summarise(out_rows, variant)


def _group(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return groups


def _block(rows):
    return {
        "n": len(rows),
        "em": avg(r["em"] for r in rows),
        "f1": avg(r["f1"] for r in rows),
        "judge": avg(1.0 if r["judge"] else 0.0 for r in rows),
        "answered": sum(1 for r in rows if r["pred"]),
    }


def summarise(rows, variant):
    n = len(rows)
    answerable = [r for r in rows if not r["abst"]]
    valid = [r for r in rows if r["valid"]]
    insufficient = [r for r in rows if not r["valid"]]
    missing_reasons = Counter()
    partial_reasons = Counter()
    for r in rows:
        missing_reasons.update(r["missing_reasons"])
        partial_reasons.update(r["partial_reasons"])
    support_groups = _group(answerable, lambda r: r["support"])
    calib = {k: _block(v) for k, v in sorted(support_groups.items())}
    ans_valid = [r for r in answerable if r["valid"]]
    ans_insufficient = [r for r in answerable if not r["valid"]]
    valid_calib = {"valid": _block(ans_valid),
                   "insufficient": _block(ans_insufficient)}
    per_type = {}
    for t, rs in sorted(_group(rows, lambda r: r["type"]).items()):
        per_type[t] = {
            "n": len(rs),
            "em": avg(r["em"] for r in rs),
            "valid_rate": avg(1.0 if r["valid"] else 0.0 for r in rs),
            "insufficient_rate": avg(0.0 if r["valid"] else 1.0 for r in rs),
            "mean_demands": avg(r["n_demands"] for r in rs),
            "support_rate": avg(1.0 if r["support"] == "supported" else 0.0
                                for r in rs),
        }
    # demand-level stats
    demand_ops = Counter()
    demand_status = Counter()
    for r in rows:
        for d in r["demands"]:
            demand_ops[d.get("op")] += 1
            demand_status[(d.get("op"), d.get("status"))] += 1
    # multi-condition prediction: does validity predict EM?
    by_ndem = {}
    for k, rs in sorted(_group(rows, lambda r: min(r["n_demands"] or 0, 5))
                        .items()):
        by_ndem[str(k)] = {
            "n": len(rs),
            "em": avg(r["em"] for r in rs),
            "valid_em": avg(r["em"] for r in rs if r["valid"]),
            "invalid_em": avg(r["em"] for r in rs if not r["valid"]),
        }
    # retrieval quality, answerable rows with gold sessions
    ret_rows = [r for r in answerable if r["gold_sessions"]
                and r["pcr_recall"] is not None]
    base_rows = [r for r in ret_rows if r["base_recall"] is not None]
    retrieval = {
        "n_with_gold": len(ret_rows),
        "pcr_macro_precision": avg(r["pcr_precision"] for r in ret_rows),
        "pcr_macro_recall": avg(r["pcr_recall"] for r in ret_rows),
        "pcr_hit_rate": avg(1.0 if (r["pcr_recall"] or 0) > 0 else 0.0
                            for r in ret_rows),
        "base_macro_precision": avg(r["base_precision"] for r in base_rows),
        "base_macro_recall": avg(r["base_recall"] for r in base_rows),
        "base_hit_rate": avg(1.0 if (r["base_recall"] or 0) > 0 else 0.0
                             for r in base_rows),
        "n_with_baseline_citation": len(base_rows),
    }
    # the gate's expected trade, read off this run
    gate_insufficient = [r for r in answerable if not r["valid"]
                         and r["support"] != "supported"]
    gate_strict = [r for r in answerable if not r["valid"]
                   or r["support"] == "unsupported"]
    na = len(answerable)
    def trade(refused):
        kept = [r for r in answerable if r not in refused]
        return {
            "refused": len(refused),
            "refused_wrong": sum(1 for r in refused if r["em"] == 0),
            "refused_correct": sum(1 for r in refused if r["em"] == 1),
            "coverage": len(kept) / na if na else None,
            "kept_em": avg(r["em"] for r in kept),
            "kept_judge": avg(1.0 if r["judge"] else 0.0 for r in kept),
            # end-to-end numbers: a refusal is an abstention, which is wrong
            # for an answerable row under EM and under the judge
            "all_em": sum(r["em"] for r in kept) / na if na else None,
            "all_judge": sum(1.0 for r in kept if r["judge"]) / na
            if na else None,
        }
    grounded_vals = [g for r in rows for g in r["grounded"] if g is not None]
    fallback_rows = [r for r in rows if r["fallback"]]
    planned_rows = [r for r in rows if not r["fallback"]]
    return {
        "variant": variant or "baseline",
        "condition_extraction": {
            "demands": len(grounded_vals),
            "grounded": sum(1 for g in grounded_vals if g),
            "accuracy": (sum(1 for g in grounded_vals if g)
                         / len(grounded_vals)) if grounded_vals else None,
            "fallback_n": len(fallback_rows),
            "fallback_em": avg(r["em"] for r in fallback_rows),
            "planned_em": avg(r["em"] for r in planned_rows),
            "fallback_valid": avg(1.0 if r["valid"] else 0.0
                                  for r in fallback_rows),
            "planned_valid": avg(1.0 if r["valid"] else 0.0
                                 for r in planned_rows),
        },
        "n": n,
        "n_answerable": len(answerable),
        "overall": _block(rows),
        "answerable": _block(answerable),
        "plan": {
            "fallback_rate": avg(1.0 if r["fallback"] else 0.0 for r in rows),
            "valid_rate": avg(1.0 if r["valid"] else 0.0 for r in rows),
            "insufficient_rate": avg(0.0 if r["valid"] else 1.0 for r in rows),
            "mean_demands": avg(r["n_demands"] for r in rows),
            "mean_missing": avg(r["n_missing"] for r in rows),
            "mean_evidence": avg(r["n_evidence"] for r in rows),
            "missing_reasons": dict(missing_reasons.most_common()),
            "partial_reasons": dict(partial_reasons.most_common()),
            "demand_ops": dict(demand_ops.most_common()),
            "demand_status": {"%s/%s" % k: v for k, v in
                              sorted(demand_status.items())},
        },
        "support": calib,
        "certificate": valid_calib,
        "per_type": per_type,
        "by_n_demands": by_ndem,
        "retrieval": retrieval,
        "gate_trade": {
            "insufficient_gate": trade(gate_insufficient),
            "strict_gate": trade(gate_strict),
        },
        "rows": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", required=True, help="saved qa_bench JSON")
    ap.add_argument("--data", default=None, help="LongMemEval oracle JSON")
    ap.add_argument("--variant", default=None,
                    choices=[None, "masked", "masked_turns", "shuffled",
                             "noise"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    report = json.load(open(args.report, encoding="utf-8"))
    dataset = L.load_cases(args.data)
    result = evaluate(report, dataset, variant=args.variant,
                      limit=args.limit or None)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print("PCR-OFFLINE variant=%s n=%d" % (result["variant"], result["n"]))
    for k in ("valid_rate", "insufficient_rate", "fallback_rate",
              "mean_demands", "mean_missing"):
        print("  %-18s %s" % (k, result["plan"][k]))
    print("  missing reasons  %s" % result["plan"]["missing_reasons"])
    print("  support          %s" % json.dumps(result["support"]))
    print("  certificate      %s" % json.dumps(result["certificate"]))
    print("  retrieval        %s" % json.dumps(result["retrieval"]))
    print("  gate trade       %s" % json.dumps(result["gate_trade"]))
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
