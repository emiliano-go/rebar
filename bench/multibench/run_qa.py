#!/usr/bin/env python3
"""Pillar 1: grounded QA and abstention on SQuAD v2 and FaithEval."""
from __future__ import annotations

import argparse
import json
import os
import time

from common import (Context, em, f1, latency_summary, load_prepared, norm,
                    rss_mb, write_json)


def score_rows(rows, impossible=False):
    n = len(rows)
    if not n:
        return {"n": 0}
    answered = [r for r in rows if not r["abstain"]]
    abstained = n - len(answered)
    out = {
        "n": n,
        "answered": len(answered),
        "abstained": abstained,
        "em": round(sum(r["em"] for r in rows) / n, 4),
        "f1": round(sum(r["f1"] for r in rows) / n, 4),
        "answerable_recall": round(len(answered) / n, 4),
    }
    if impossible:
        out.update({
            "precision_none": round(abstained / n, 4),
            "false_positive_rate": round(len(answered) / n, 4),
        })
    return out


def squad():
    data = load_prepared("squad2_1k.json")
    rows = {"span": [], "full": []}
    lat = {"span": [], "full": []}
    for p in data["paragraphs"]:
        with Context(p["context"], "paragraph.txt") as ctx:
            for qa in p["qas"]:
                golds = [a["text"] for a in qa.get("answers") or []]
                impossible = bool(qa.get("is_impossible"))
                for mode in ("span", "full"):
                    status, value, span, ms = ctx.ask(qa["question"], mode)
                    lat[mode].append(ms)
                    abstain = status == "abstain"
                    pred = "" if abstain else (value if isinstance(value, str) else str(value))
                    if impossible:
                        e = f = 0
                    else:
                        e = em(pred, golds) if pred else 0
                        f = f1(pred, golds) if pred else 0.0
                    rows[mode].append({
                        "id": qa.get("id"),
                        "question": qa["question"],
                        "impossible": impossible,
                        "status": status,
                        "reason": None if not abstain else str(value),
                        "pred": pred[:500],
                        "golds": golds,
                        "em": e, "f1": round(f, 4),
                        "abstain": abstain, "ms": round(ms, 2),
                    })
    out = {"benchmark": "SQuAD v2 dev 1k slice", "slice": "seed-42 random 1k qas",
           "dataset": data["dataset"], "split": data["split"],
           "answerable": sum(1 for r in rows["span"] if not r["impossible"]),
           "impossible": sum(1 for r in rows["span"] if r["impossible"]),
           "modes": {}}
    for mode in ("span", "full"):
        answerable = [r for r in rows[mode] if not r["impossible"]]
        imp = [r for r in rows[mode] if r["impossible"]]
        out["modes"][mode] = {
            "answerable": score_rows(answerable),
            "impossible": score_rows(imp, impossible=True),
            "latency_ms": latency_summary(lat[mode]),
        }
    out["peak_rss_mb"] = rss_mb()
    out["examples"] = rows["span"][:20]
    return out


def faitheval():
    out = {"benchmark": "FaithEval", "slices": {}}
    for name, impossible in [("faitheval_inconsistent_500.json", False),
                             ("faitheval_unanswerable_500.json", True)]:
        data = load_prepared(name)
        rows = {"span": [], "full": []}
        lat = {"span": [], "full": []}
        for item in data["rows"]:
            golds = item.get("answers") or ["unanswerable"]
            if isinstance(golds, str):
                golds = [golds]
            with Context(item["context"], "context.txt") as ctx:
                for mode in ("span", "full"):
                    status, value, span, ms = ctx.ask(item["question"], mode)
                    lat[mode].append(ms)
                    abstain = status == "abstain"
                    pred = "" if abstain else (value if isinstance(value, str) else str(value))
                    if impossible:
                        e = f = 0
                        relaxed = 0
                    else:
                        e = em(pred, golds) if pred else 0
                        f = f1(pred, golds) if pred else 0.0
                        pn = norm(pred)
                        relaxed = int(bool(pn) and any(
                            norm(g) and (norm(g) in pn or pn in norm(g)) for g in golds))
                    rows[mode].append({
                        "id": item["id"], "question": item["question"],
                        "subset": item.get("subset"), "status": status,
                        "reason": str(value) if abstain else None,
                        "pred": pred[:500], "golds": golds,
                        "em": e, "f1": round(f, 4), "relaxed": relaxed,
                        "abstain": abstain, "ms": round(ms, 2),
                    })
        key = "unanswerable" if impossible else "inconsistent"
        out["slices"][key] = {"dataset": data["dataset"], "n": len(rows["span"]),
                              "modes": {}, "examples": rows["span"][:10]}
        for mode in ("span", "full"):
            rr = rows[mode]
            out["slices"][key]["modes"][mode] = {
                "metrics": score_rows(rr, impossible=impossible),
                "relaxed_accuracy": round(sum(r["relaxed"] for r in rr) / len(rr), 4),
                "latency_ms": latency_summary(lat[mode]),
            }
    out["peak_rss_mb"] = rss_mb()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/qa.json")
    args = ap.parse_args()
    t0 = time.time()
    result = {"pillar": "1. Grounded QA & Abstention",
              "squad_v2": squad(), "faitheval": faitheval(),
              "seconds": round(time.time() - t0, 1),
              "not_run": {
                  "nq_open_context": "NQ-Open has questions+answers but no oracle/distractor context in the public release; a context-free score would not be the stated protocol."
              }}
    write_json(args.out, result)
    print("QA-DONE %.1fs" % result["seconds"])


if __name__ == "__main__":
    main()
