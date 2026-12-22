#!/usr/bin/env python3
"""Pillar 2: fact verification and NLI (FEVER, HaluEval, ANLI R3)."""
from __future__ import annotations

import argparse
import os
import time

from common import (configure_env, latency_summary, load_prepared, rss_mb,
                    write_json)

LABELS = ("entailment", "contradiction", "neutral")


def get_backend():
    configure_env()
    from organ.cq_core_backend import get_cq_backend
    backend = get_cq_backend()
    if backend is None:
        raise SystemExit("CQ backend unavailable; set REBAR_CQ_MODEL or build the Rust lib")
    return backend


def predict(backend, evidence, claim, mode="grounded"):
    t0 = time.perf_counter()
    if mode == "grounded" and hasattr(backend, "verify_nli_grounded"):
        p_ent, p_con, p_ins, reason = backend.verify_nli_grounded(evidence, claim)
    else:
        p_ent, p_con, p_ins = backend.verify_nli(evidence, claim)
        reason = None
    probs = {"entailment": float(p_ent), "contradiction": float(p_con),
             "neutral": float(p_ins)}
    label = max(probs, key=probs.get)
    return label, probs, reason, (time.perf_counter() - t0) * 1000.0


def class_metrics(rows, labels):
    n = len(rows)
    counts = {lab: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for lab in labels}
    correct = 0
    for r in rows:
        gold, pred = r["gold"], r["pred"]
        counts[gold]["support"] += 1
        if pred == gold:
            counts[gold]["tp"] += 1
            correct += 1
        else:
            counts[pred]["fp"] += 1
            counts[gold]["fn"] += 1
    per = {}
    for lab in labels:
        c = counts[lab]
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        f = 2 * p * rec / (p + rec) if p + rec else 0.0
        per[lab] = {"precision": round(p, 4), "recall": round(rec, 4),
                    "f1": round(f, 4), "support": c["support"]}
    macro = sum(v["f1"] for v in per.values()) / len(labels)
    return {
        "n": n, "accuracy": round(correct / n, 4) if n else 0.0,
        "macro_f1": round(macro, 4),
        "per_class": per,
        "false_entailment_rate": round(
            sum(1 for r in rows if r["pred"] == "entailment" and r["gold"] != "entailment")
            / max(1, sum(1 for r in rows if r["gold"] != "entailment")), 4),
    }


def run_three_class(backend, data, name, labels=LABELS, mode="grounded"):
    rows, lat, errors = [], [], 0
    for item in data["rows"]:
        try:
            pred, probs, reason, ms = predict(
                backend, item["premise"], item["hypothesis"], mode)
        except Exception as exc:  # noqa: BLE001
            errors += 1
            pred, probs, reason, ms = "neutral", {}, str(exc), 0.0
        rows.append({"id": item["id"], "gold": item["label"], "pred": pred,
                     "probs": probs, "override": reason, "ms": round(ms, 2)})
        lat.append(ms)
    out = class_metrics(rows, labels)
    out.update({"latency_ms": latency_summary(lat), "errors": errors,
                "examples": rows[:10]})
    return out, rows


def run_halueval(backend, data, name, mode="grounded"):
    rows, lat, errors = [], [], 0
    for item in data["rows"]:
        for gold_binary, claim in ((0, item["correct"]), (1, item["hallucinated"])):
            try:
                pred, probs, reason, ms = predict(backend, item["evidence"], claim, mode)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                pred, probs, reason, ms = "neutral", {}, str(exc), 0.0
            # HaluEval's task is binary: is the supplied response hallucinated?
            # A response is flagged when the verifier does not entail it.
            bin_pred = 0 if pred == "entailment" else 1
            rows.append({
                "id": item["id"], "gold_hallucinated": gold_binary,
                "pred_label": pred, "pred_hallucinated": bin_pred,
                "probs": probs, "override": reason, "ms": round(ms, 2),
            })
            lat.append(ms)
    n = len(rows)
    tp = sum(1 for r in rows if r["gold_hallucinated"] == 1 and r["pred_hallucinated"] == 1)
    tn = sum(1 for r in rows if r["gold_hallucinated"] == 0 and r["pred_hallucinated"] == 0)
    fp = sum(1 for r in rows if r["gold_hallucinated"] == 0 and r["pred_hallucinated"] == 1)
    fn = sum(1 for r in rows if r["gold_hallucinated"] == 1 and r["pred_hallucinated"] == 0)
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * rec / (p + rec) if p + rec else 0.0
    strict_hallucinated = sum(1 for r in rows if r["pred_label"] == "contradiction")
    return {
        "n": n, "accuracy": round((tp + tn) / n, 4) if n else 0.0,
        "hallucination_recall": round(rec, 4),
        "hallucination_precision": round(p, 4),
        "hallucination_f1": round(f, 4),
        "false_positive_rate": round(fp / max(1, fp + tn), 4),
        "correct_audited": tn, "correct_flagged_hallucinated": fp,
        "hallucinated_audited": tp, "hallucinated_missed": fn,
        "predicted_contradiction": strict_hallucinated,
        "latency_ms": latency_summary(lat), "errors": errors,
        "examples": rows[:10],
    }, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/nli.json")
    args = ap.parse_args()
    backend = get_backend()
    t0 = time.time()
    out = {"pillar": "2. Fact Verification & NLI",
           "backend": getattr(backend, "size_mb", None),
           "results": {}}
    for name, key in [("fever_1k.json", "fever"),
                      ("anli_r3_1k.json", "anli_r3")]:
        data = load_prepared(name)
        summary, rows = run_three_class(backend, data, name)
        summary.update({"dataset": data["dataset"], "split": data["split"]})
        out["results"][key] = summary
    for name, key in [("halueval_qa_500.json", "halueval_qa"),
                      ("halueval_sum_500.json", "halueval_summarization")]:
        data = load_prepared(name)
        summary, rows = run_halueval(backend, data, name)
        summary.update({"dataset": data["dataset"], "config": data["config"]})
        out["results"][key] = summary
    out["peak_rss_mb"] = rss_mb()
    out["seconds"] = round(time.time() - t0, 1)
    write_json(args.out, out)
    print("NLI-DONE %.1fs" % out["seconds"])


if __name__ == "__main__":
    main()
