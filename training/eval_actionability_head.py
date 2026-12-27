#!/usr/bin/env python3
"""Open-held-out acceptance gate for the schema-conditioned actionability head."""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("REBAR_ACTIONABILITY_HEAD", "1")
from organ import actionability_head as H  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="/data/agent-work/tmp/actionability_eval_scored.jsonl")
    ap.add_argument("--report", default="/data/agent-work/tmp/actionability_acceptance.json")
    ap.add_argument("--missing-method-threshold", type=float, default=0.90)
    ap.add_argument("--missing-param-threshold", type=float, default=0.55)
    ap.add_argument("--no-call-threshold", type=float, default=0.55)
    ap.add_argument("--min-mm-recall", type=float, default=0.40)
    ap.add_argument("--min-mm-precision", type=float, default=0.45)
    ap.add_argument("--max-false-block", type=float, default=0.06)
    ap.add_argument("--min-no-call-precision", type=float, default=0.95)
    ap.add_argument("--min-mp-recall", type=float, default=0.85)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.eval, encoding="utf-8") if l.strip()]
    parsed = []
    for r in rows:
        pr = H.classify(r.get("query", ""), r.get("tools") or [])
        parsed.append((r, pr))
    # Head-level argmax metrics (reported for diagnostics).
    diag = {"n": len(rows)}
    for lab in ("call", "no_call", "clarify"):
        tp = sum(1 for r, p in parsed if r["action"] == lab and p["action"] == lab)
        pred = sum(1 for r, p in parsed if p["action"] == lab)
        true = sum(1 for r, p in parsed if r["action"] == lab)
        diag[f"action_{lab}_precision"] = tp / max(1, pred)
        diag[f"action_{lab}_recall"] = tp / max(1, true)
    for lab in ("satisfiable", "missing_method", "missing_param"):
        tp = sum(1 for r, p in parsed if r["capability"] == lab and p["capability"] == lab)
        pred = sum(1 for r, p in parsed if p["capability"] == lab)
        true = sum(1 for r, p in parsed if r["capability"] == lab)
        diag[f"cap_{lab}_precision"] = tp / max(1, pred)
        diag[f"cap_{lab}_recall"] = tp / max(1, true)
    # Runtime-style gates use confidence thresholds and action agreement.
    mm_rows = [(r, p) for r, p in parsed
               if r["source"] in ("open_fc_counterfactual_missing_method",
                                   "open_schema_doc_missing_method")]
    normal_rows = [(r, p) for r, p in parsed
                   if r["action"] == "call" and r["capability"] == "satisfiable"]
    mm_true = [r["capability"] == "missing_method" for r, _ in parsed]
    normal_n = sum(1 for r, _ in parsed
                   if r["action"] == "call" and r["capability"] == "satisfiable")
    missing_n = sum(mm_true)
    threshold_scan = []
    for th in (0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90):
        for require_action in (True, False):
            preds = [(not require_action or p["action"] == "clarify")
                     and p["capability_probs"].get("missing_method", 0.0) >= th
                     for _r, p in parsed]
            t = sum(1 for a, b in zip(preds, mm_true) if a and b)
            fp = sum(1 for (r, _p), m in zip(parsed, preds)
                     if m and r["action"] == "call" and r["capability"] == "satisfiable")
            threshold_scan.append({"threshold": th,
                                   "require_action_clarify": require_action,
                                   "recall": t / max(1, missing_n),
                                   "precision": t / max(1, sum(preds)),
                                   "false_block_rate": fp / max(1, normal_n)})
    # Runtime integration uses capability confidence for missing_method
    # (the action head may still call it a request).
    mm_pred = [p["capability_probs"].get("missing_method", 0.0)
               >= args.missing_method_threshold for _r, p in parsed]
    tp = sum(1 for a, b in zip(mm_pred, mm_true) if a and b)
    fp_norm = sum(1 for (r, _p), m in zip(parsed, mm_pred)
                  if m and r["action"] == "call" and r["capability"] == "satisfiable")
    mm_recall = tp / max(1, missing_n)
    mm_precision = tp / max(1, sum(mm_pred))
    false_block = fp_norm / max(1, normal_n)
    no_call_pred = [p["action_probs"].get("no_call", 0.0) >= args.no_call_threshold
                    for _r, p in parsed]
    no_call_true = [r["action"] == "no_call" for r, _ in parsed]
    nctp = sum(1 for a, b in zip(no_call_pred, no_call_true) if a and b)
    no_call_precision = nctp / max(1, sum(no_call_pred))
    # Missing-param clarification recall with action agreement.
    mp_true = [r["capability"] == "missing_param" for r, _ in parsed]
    mp_pred = []
    for r, p in parsed:
        mp = (p["action"] == "clarify"
              and p["capability_probs"].get("missing_param", 0.0) >= args.missing_param_threshold)
        mp_pred.append(mp)
    mptp = sum(1 for a, b in zip(mp_pred, mp_true) if a and b)
    mp_recall = mptp / max(1, sum(mp_true))
    gate = {
        "missing_method_recall": mm_recall,
        "missing_method_precision": mm_precision,
        "false_block_rate": false_block,
        "no_call_precision": no_call_precision,
        "missing_param_recall": mp_recall,
    }
    verdict = {
        "missing_method_recall": mm_recall >= args.min_mm_recall,
        "missing_method_precision": mm_precision >= args.min_mm_precision,
        "false_block_rate": false_block <= args.max_false_block,
        "no_call_precision": no_call_precision >= args.min_no_call_precision,
        "missing_param_recall": mp_recall >= args.min_mp_recall,
    }
    report = {"thresholds": vars(args), "gate": gate, "verdict": verdict,
              "passed": all(verdict.values()), "head_diagnostics": diag,
              "missing_method_threshold_scan": threshold_scan,
              "no_bfcl_episodes": True, "no_bfcl_gold": True}
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
