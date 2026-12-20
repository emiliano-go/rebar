#!/usr/bin/env python3
"""Analyze PCR engine runs: trace certificates and gate deltas.

Two modes, both read real ``qa_bench`` reports:

trace
  Reads a PCR trace-only report (``--answer pcr``, ``REBAR_PCR_GATE=trace``)
  and a baseline report of the same selection, and reports: how many rows the
  certificate covered, whether the governed index was visible, plan validity,
  missing reasons, answer-support calibration (EM and local-judge rate per
  verdict), and a replay of each gate policy with refusals counted the way the
  benchmark counts them (an abstention on an answerable row is wrong).  The
  dev/held-out split is shown separately so a policy chosen on dev can be
  checked on held-out.

gate
  Reads a gate report and the baseline, and reports the exact EM/F1/judge
  delta, per type, plus how many rows the gate refused and how many of those
  were correct before the gate.

Run:
  python3 analyze_pcr_trace.py trace --baseline baseline_fixed_120_local.json \
      --trace pcr_trace_fixed_120.json --out analysis_trace_120.json
  python3 analyze_pcr_trace.py gate --baseline baseline_fixed_120_local.json \
      --gate gate_insufficient_120.json --out analysis_gate_insufficient_120.json
"""
import argparse
import json
import sys
from collections import Counter

import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tool_system"))
sys.path.insert(0, REPO)

from longmemeval_run import heldout  # noqa: E402


def avg(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def rows_by_qid(report):
    return {r["base_qid"]: r for r in report.get("rows") or []
            if r.get("variant", "baseline") == "baseline"}


def pcr_of(row):
    fusion = row.get("fusion") or {}
    if fusion.get("pcr"):
        return fusion["pcr"]
    result = row.get("result") or {}
    return (result.get("fused_answer") or {}).get("pcr")


def judge(row):
    return bool(row.get("judge_label"))


def block(rows):
    return {"n": len(rows), "em": avg(r["em"] for r in rows),
            "f1": avg(r["f1"] for r in rows),
            "judge": avg(1.0 if judge(r) else 0.0 for r in rows)}


def split(rows):
    return {"dev": [r for r in rows if not heldout(r["base_qid"])],
            "heldout": [r for r in rows if heldout(r["base_qid"])]}


def gate_trade(rows, refuse):
    """Replay a gate: refusals become abstentions, which are wrong when the
    row is answerable and right when it is an abstention row that was wrong."""
    ans = [r for r in rows if not r["abst"]]
    by_qid = {r["base_qid"]: r for r in rows}
    refused = [r for r in ans if refuse(r)]
    kept = [r for r in ans if r not in refused]
    # overall accuracy: refusal on an answerable row scores 0; a refusal on an
    # abstention row scores 1 (the protocol's abstention credit)
    gained = 0
    after = 0
    for r in rows:
        if refuse(r):
            if r["abst"]:
                # a refusal on an abstention row is the protocol's correct
                # answer, whether or not the system had refused before
                after += 1
                gained += 0 if r["ok"] else 1
            # a refusal on an answerable row scores 0, whatever it was
        else:
            after += r["correct"]
    base_acc = avg(r["correct"] for r in rows)
    new_acc = after / len(rows)
    return {
        "refused_answerable": len(refused),
        "refused_correct": sum(1 for r in refused if r["em"] == 1),
        "refused_wrong": sum(1 for r in refused if r["em"] == 0),
        "coverage_answerable": len(kept) / len(ans) if ans else None,
        "kept_em": avg(r["em"] for r in kept),
        "kept_judge": avg(1.0 if judge(r) else 0.0 for r in kept),
        "all_em": sum(r["em"] for r in kept) / len(ans) if ans else None,
        "all_judge": sum(1.0 for r in kept if judge(r)) / len(ans)
        if ans else None,
        "abst_gained": gained,
        "base_acc": base_acc,
        "new_acc": new_acc,
        "acc_delta": (new_acc - base_acc) if base_acc is not None else None,
    }


def analyze_trace(base, trace):
    base_rows = rows_by_qid(base)
    rows = trace.get("rows") or []
    paired = [r for r in rows if r["base_qid"] in base_rows]
    traced = [r for r in paired if pcr_of(r)]
    certs = [(r, pcr_of(r)) for r in traced]
    answerable = [(r, c) for r, c in certs if not r["abst"]]

    def cert_valid(c):
        return bool(c.get("valid"))

    def support(c):
        return (c.get("answer_support") or {}).get("verdict")

    by_valid = {}
    for r, c in answerable:
        by_valid.setdefault("valid" if cert_valid(c)
                            else "insufficient", []).append(r)
    by_support = {}
    for r, c in answerable:
        by_support.setdefault(str(support(c)), []).append(r)
    index_entries = [(c.get("index") or {}).get("entries") for _, c in certs]

    def refuse_insufficient(r):
        c = pcr_of(r) or {}
        return not c.get("valid") and support(c) != "supported"

    def refuse_strict(r):
        c = pcr_of(r) or {}
        return not c.get("valid") or support(c) == "unsupported"

    def refuse_unsupported(r):
        c = pcr_of(r) or {}
        return support(c) == "unsupported"

    def refuse_both(r):
        c = pcr_of(r) or {}
        return not c.get("valid") and support(c) == "unsupported"

    gates = {"insufficient": refuse_insufficient, "strict": refuse_strict,
             "unsupported": refuse_unsupported,
             "missing_and_unsupported": refuse_both}
    trade = {name: gate_trade(rows, fn) for name, fn in gates.items()}
    trade_split = {}
    for part, rs in split(rows).items():
        trade_split[part] = {name: gate_trade(rs, fn)
                             for name, fn in gates.items()}
    return {
        "n_rows": len(rows),
        "n_paired": len(paired),
        "n_traced": len(traced),
        "n_answerable_traced": len(answerable),
        "index_available_rate": avg(
            1.0 if (n or 0) > 0 else 0.0 for n in index_entries),
        "index_entries_mean": avg(n for n in index_entries
                                  if n is not None),
        "valid_rate": avg(1.0 if cert_valid(c) else 0.0 for _, c in certs),
        "fallback_rate": avg(1.0 if c.get("fallback") else 0.0 for _, c in certs),
        "mean_demands": avg(c.get("n_demands") for _, c in certs),
        "missing_reasons": dict(Counter(
            m.get("reason") for _, c in certs
            for m in c.get("missing") or [])),
        "support": dict(Counter(str(support(c)) for _, c in certs)),
        "by_valid": {k: block(v) for k, v in by_valid.items()},
        "by_support": {k: block(v) for k, v in by_support.items()},
        "gate_replay_all_rows": trade,
        "gate_replay_split": trade_split,
        "baseline_overall": block(rows),
    }


def analyze_gate(base, gate):
    base_rows = rows_by_qid(base)
    gate_rows = rows_by_qid(gate)
    common = [q for q in gate_rows if q in base_rows]
    b = [base_rows[q] for q in common]
    g = [gate_rows[q] for q in common]
    per_type = {}
    for t in sorted({r["type"] for r in g}):
        bb = [r for r in b if r["type"] == t]
        gg = [r for r in g if r["type"] == t]
        per_type[t] = {"n": len(gg),
                       "base_em": block(bb)["em"],
                       "gate_em": block(gg)["em"],
                       "delta_em": (block(gg)["em"] or 0)
                       - (block(bb)["em"] or 0),
                       "base_judge": block(bb)["judge"],
                       "gate_judge": block(gg)["judge"]}
    def refused_by_pcr(r):
        if r.get("status") != "abstain":
            return False
        detail = str((r.get("result") or {}).get("detail") or "")
        return detail.startswith("pcr:") or "pcr" in str(
            (r.get("result") or {}).get("reason") or "")

    refused = [r for r in g if refused_by_pcr(r)]
    lost = [r for r in refused if base_rows[r["base_qid"]]["em"] == 1]
    gained = [r for r in refused if base_rows[r["base_qid"]]["abst"]
              and not base_rows[r["base_qid"]]["ok"]]
    return {
        "n": len(common),
        "baseline": block(b),
        "gate": block(g),
        "delta_em": (block(g)["em"] or 0) - (block(b)["em"] or 0),
        "delta_f1": (block(g)["f1"] or 0) - (block(b)["f1"] or 0),
        "delta_judge": (block(g)["judge"] or 0) - (block(b)["judge"] or 0),
        "refused": len(refused),
        "refused_lost_correct": len(lost),
        "refused_gained_abst": len(gained),
        "per_type": per_type,
        "summary": gate.get("summary", {}).get("overall_em"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("trace", "gate"))
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--trace")
    ap.add_argument("--gate")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    base = load(args.baseline)
    if args.mode == "trace":
        if not args.trace:
            ap.error("trace mode needs --trace")
        out = analyze_trace(base, load(args.trace))
    else:
        if not args.gate:
            ap.error("gate mode needs --gate")
        out = analyze_gate(base, load(args.gate))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1)[:6000])
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
