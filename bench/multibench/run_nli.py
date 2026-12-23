#!/usr/bin/env python3
"""Pillar 2: fact verification and NLI (FEVER, HaluEval, ANLI R3).

Decision layers, in order:
  1. neural NLI head (``backend.verify_nli``),
  2. OOD prior / calibration / abstain guard fitted on a *separate* dev split
     (``nli_calibration.json``; disabled with ``--calibration none``),
  3. deterministic negation/date/number override from the product pipeline.

Every intermediate probability is stored in the ``.rows.jsonl`` sidecar so
metrics can be recomputed without another 75-minute model run.
"""
from __future__ import annotations

import argparse
import json
import os
import time

from common import (configure_env, latency_summary, load_prepared, rss_mb,
                    write_json)
from nli_scoring import (apply_prior, binary_metrics, containment_score, decide,
                         is_short_answer, pair_support, pairwise_assignments,
                         pairwise_outcomes, pairwise_summary,
                         three_class_metrics)

LABELS = ("entailment", "contradiction", "neutral")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CALIBRATION = os.path.join(HERE, "nli_calibration.json")
_OVERRIDE = None


def get_backend():
    global _OVERRIDE
    configure_env()
    from organ.cq_core_backend import get_cq_backend
    from organ.non_generative_pipeline import verify_nli_deterministic_override

    _OVERRIDE = verify_nli_deterministic_override
    backend = get_cq_backend()
    if backend is None:
        raise SystemExit("CQ backend unavailable; set REBAR_CQ_MODEL or build the Rust lib")
    return backend


def load_calibration(path):
    if not path or str(path).lower() in ("none", "off", "0", "false"):
        return None
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get("params", payload)


def predict(backend, evidence, claim, params=None, mode="grounded"):
    t0 = time.perf_counter()
    raw = tuple(float(x) for x in backend.verify_nli(evidence, claim))
    calibrated = apply_prior(raw, params) if params else raw
    out = {
        "probs_raw": list(raw),
        "probs_cal": list(calibrated),
        "override_raw": None,
        "override_cal": None,
        "pred_raw": LABELS[max(range(3), key=lambda i: raw[i])],
        "pred_cal": LABELS[max(range(3), key=lambda i: calibrated[i])],
        "abstained_cal": False,
    }
    if mode == "grounded" and _OVERRIDE is not None:
        o_raw = _OVERRIDE(evidence, claim, *raw)
        o_cal = _OVERRIDE(evidence, claim, *calibrated)
        out["override_raw"] = o_raw[3]
        out["override_cal"] = o_cal[3]
        out["pred_raw"] = LABELS[max(range(3), key=lambda i: o_raw[i])]
        label, abstained = decide(o_cal[:3], params)
        out["pred_cal"] = label
        out["abstained_cal"] = abstained
    else:
        label, abstained = decide(calibrated, params)
        out["pred_cal"] = label
        out["abstained_cal"] = abstained
    out["ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out


def _three_class_block(rows, pred_key):
    return three_class_metrics(
        [r["gold"] for r in rows], [r[pred_key] for r in rows], LABELS)


def run_three_class(backend, data, name, params=None, mode="grounded", limit=None):
    rows, lat, errors = [], [], 0
    items = data["rows"][:limit] if limit else data["rows"]
    for item in items:
        try:
            res = predict(backend, item["premise"], item["hypothesis"], params, mode)
        except Exception as exc:  # noqa: BLE001
            errors += 1
            res = {"probs_raw": [], "probs_cal": [], "override_raw": str(exc),
                   "override_cal": str(exc), "pred_raw": "neutral",
                   "pred_cal": "neutral", "abstained_cal": False, "ms": 0.0}
        rows.append({"id": item["id"], "gold": item["label"], **res})
        lat.append(res["ms"])
    raw = _three_class_block(rows, "pred_raw")
    cal = _three_class_block(rows, "pred_cal")
    out = dict(cal if params else raw)
    out.update({
        "raw": raw,
        "calibrated": cal,
        "calibration_enabled": bool(params),
        "abstained": sum(1 for r in rows if r.get("abstained_cal")),
        "latency_ms": latency_summary(lat),
        "errors": errors,
        "examples": rows[:10],
    })
    return out, rows


def _pairwise_block(rows, support_key):
    view = [{"pair_id": r["pair_id"], "gold_hallucinated": r["gold_hallucinated"],
             "support": r[support_key]} for r in rows]
    return pairwise_summary(pairwise_outcomes(view))


def run_halueval(backend, data, name, params=None, mode="grounded", limit=None):
    rows, lat, errors = [], [], 0
    items = data["rows"][:limit] if limit else data["rows"]
    for item in items:
        for gold_binary, claim in ((0, item["correct"]), (1, item["hallucinated"])):
            try:
                res = predict(backend, item["evidence"], claim, params, mode)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                res = {"probs_raw": [], "probs_cal": [], "override_raw": str(exc),
                       "override_cal": str(exc), "pred_raw": "neutral",
                       "pred_cal": "neutral", "abstained_cal": False, "ms": 0.0}
            short = is_short_answer(claim)
            cont = containment_score(claim, item["evidence"])
            rows.append({
                "pair_id": item["id"], "gold_hallucinated": gold_binary,
                "claim": claim[:200],
                "containment": round(cont, 4), "short": short,
                # neutral is NOT hallucination: only a contradiction flag counts
                "pred_binary_raw": int(res["pred_raw"] == "contradiction"),
                "pred_binary_cal": int(res["pred_cal"] == "contradiction"),
                "support_raw": pair_support(res["probs_raw"], cont, short)
                if res["probs_raw"] else (0, 0.0),
                "support_cal": pair_support(res["probs_cal"], cont, short)
                if res["probs_cal"] else (0, 0.0),
                **res,
            })
            lat.append(res["ms"])
    for key, field in (("support_raw", "pred_pair_raw"),
                       ("support_cal", "pred_pair_cal")):
        assigned = pairwise_assignments(rows, key)
        for r in rows:
            r[field] = assigned.get((r["pair_id"], r["gold_hallucinated"]), 0)

    pair_raw = binary_metrics(rows, "pred_pair_raw")
    pair_cal = binary_metrics(rows, "pred_pair_cal")
    indep_raw = binary_metrics(rows, "pred_binary_raw")
    indep_cal = binary_metrics(rows, "pred_binary_cal")
    out = dict(pair_cal if params else pair_raw)
    out.update({
        "raw": pair_raw,
        "calibrated": pair_cal,
        "pairwise_decision": pair_cal if params else pair_raw,
        "independent": indep_cal if params else indep_raw,
        "independent_raw": indep_raw,
        "independent_cal": indep_cal,
        "calibration_enabled": bool(params),
        "pairwise": _pairwise_block(rows, "support_cal" if params else "support_raw"),
        "pairwise_raw": _pairwise_block(rows, "support_raw"),
        "pairwise_cal": _pairwise_block(rows, "support_cal"),
        "answer_contained_rate": round(
            sum(1 for r in rows if r["gold_hallucinated"] == 0 and r["containment"] >= 1.0)
            / max(1, sum(1 for r in rows if r["gold_hallucinated"] == 0)), 4),
        "hallucination_contained_rate": round(
            sum(1 for r in rows if r["gold_hallucinated"] == 1 and r["containment"] >= 1.0)
            / max(1, sum(1 for r in rows if r["gold_hallucinated"] == 1)), 4),
        "abstained": sum(1 for r in rows if r["abstained_cal"]),
        "latency_ms": latency_summary(lat),
        "errors": errors,
        "examples": rows[:10],
    })
    return out, rows


def _write_rows(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote %s (%d rows)" % (path, len(rows)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/nli.json")
    ap.add_argument("--rows-out", default=None,
                    help="per-item JSONL sidecar (default: <out>.rows.jsonl)")
    ap.add_argument("--calibration", default=DEFAULT_CALIBRATION,
                    help="fitted prior JSON, or 'none' to disable")
    ap.add_argument("--mode", choices=("grounded", "neural"), default="grounded")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap items per slice (debug runs only)")
    args = ap.parse_args()

    params = load_calibration(args.calibration)
    backend = get_backend()
    t0 = time.time()
    out = {"pillar": "2. Fact Verification & NLI",
           "backend": getattr(backend, "size_mb", None),
           "calibration": dict(params) if params else None,
           "mode": args.mode,
           "results": {}}
    all_rows = []
    for name, key in [("fever_1k.json", "fever"),
                      ("anli_r3_1k.json", "anli_r3")]:
        data = load_prepared(name)
        summary, rows = run_three_class(backend, data, name, params, args.mode, args.limit)
        summary.update({"dataset": data["dataset"], "split": data["split"]})
        out["results"][key] = summary
        all_rows.extend({"slice": key, **r} for r in rows)
    for name, key in [("halueval_qa_500.json", "halueval_qa"),
                      ("halueval_sum_500.json", "halueval_summarization")]:
        data = load_prepared(name)
        summary, rows = run_halueval(backend, data, name, params, args.mode, args.limit)
        summary.update({"dataset": data["dataset"], "config": data["config"]})
        out["results"][key] = summary
        all_rows.extend({"slice": key, **r} for r in rows)
    out["peak_rss_mb"] = rss_mb()
    out["seconds"] = round(time.time() - t0, 1)
    write_json(args.out, out)
    rows_out = args.rows_out or (os.path.splitext(args.out)[0] + ".rows.jsonl")
    _write_rows(rows_out, all_rows)
    print("NLI-DONE %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
