#!/usr/bin/env python3
"""Pillar 5: multi-hop arithmetic/aggregation (DROP, TAT-QA, HotpotQA)."""
from __future__ import annotations

import argparse
import time

from common import (Context, em, f1, latency_summary, load_prepared, norm,
                    numeric_em, rss_mb, write_json)


def evaluate(name, path, numeric=False):
    data = load_prepared(path)
    modes = {"span": [], "full": []}
    lat = {"span": [], "full": []}
    for item in data["rows"]:
        with Context(item["context"], "context.txt") as ctx:
            for mode in ("span", "full"):
                status, value, span, ms = ctx.ask(item["question"], mode)
                lat[mode].append(ms)
                abstain = status == "abstain"
                pred = "" if abstain else (value if isinstance(value, str) else str(value))
                e = numeric_em(pred, item["golds"]) if numeric and pred else (
                    em(pred, item["golds"]) if pred else 0)
                f = f1(pred, item["golds"]) if pred else 0.0
                modes[mode].append({
                    "id": item["id"], "question": item["question"],
                    "status": status, "reason": str(value) if abstain else None,
                    "pred": pred[:500], "golds": item["golds"],
                    "em": e, "f1": round(f, 4), "abstain": abstain,
                    "ms": round(ms, 2),
                })
    out = {"dataset": data["dataset"], "name": name, "n": len(data["rows"]),
           "modes": {}, "peak_rss_mb": rss_mb()}
    for mode in ("span", "full"):
        rows = modes[mode]
        out["modes"][mode] = {
            "em": round(sum(r["em"] for r in rows) / len(rows), 4) if rows else 0.0,
            "f1": round(sum(r["f1"] for r in rows) / len(rows), 4) if rows else 0.0,
            "answered": sum(1 for r in rows if not r["abstain"]),
            "abstain_rate": round(sum(1 for r in rows if r["abstain"]) / len(rows), 4) if rows else 0.0,
            "latency_ms": latency_summary(lat[mode]),
            "examples": rows[:10],
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/multihop.json")
    args = ap.parse_args()
    t0 = time.time()
    result = {"pillar": "5. Multi-Hop Arithmetic & Aggregation", "results": {}}
    result["results"]["drop"] = evaluate("DROP numeric/counting", "drop_200.json", numeric=True)
    result["results"]["tatqa"] = evaluate("TAT-QA span/numeric", "tatqa_200.json", numeric=True)
    result["results"]["hotpotqa"] = evaluate("HotpotQA distractor", "hotpot_200.json")
    result["seconds"] = round(time.time() - t0, 1)
    write_json(args.out, result)
    print("MULTIHOP-DONE %.1fs" % result["seconds"])


if __name__ == "__main__":
    main()
