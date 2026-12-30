#!/usr/bin/env python3
"""Calibration and risk-coverage report for the semantic router.

Usage:
    .venv/bin/python tool_system/calibration_report.py
    .venv/bin/python tool_system/calibration_report.py --json /tmp/report.json
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

calibration = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'calibration')

DEFAULT_VAL = os.path.join(ROOT, "bench", "calibration", "val.jsonl")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_report(rows, router=None, limit=0, batch_size=32):
    """Measure routed predictions on ``rows``; returns a JSON-safe dict."""
    rows = list(rows or [])
    if limit and limit > 0:
        rows = rows[:int(limit)]
    if router is None:
        router = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.semantic_route')
    if not getattr(router, "available", lambda: False)():
        return {"status": "INVALID", "reason": "semantic router unavailable",
                "rows": len(rows)}
    texts = [str(r.get("text") or "") for r in rows]
    try:
        results = router.route_many(texts, batch_size=batch_size)
    except AttributeError:
        results = [router.route(t) for t in texts]
    pairs = []
    by_tool = {}
    routed = correct = 0
    for row, res in zip(rows, results):
        if res is None:
            continue
        routed += 1
        good = (res.get("tool") == row.get("tool")
                and res.get("action") == row.get("action"))
        correct += 1 if good else 0
        pairs.append((res.get("confidence"), good))
        tool = str(row.get("tool") or "none")
        t = by_tool.setdefault(tool, {"routed": 0, "correct": 0,
                                      "pairs": []})
        t["routed"] += 1
        t["correct"] += 1 if good else 0
        t["pairs"].append((res.get("confidence"), good))
    n = len(rows)
    cal = calibration.calibration_metrics(pairs)
    rc = calibration.risk_coverage(pairs, coverages=(0.8, 0.6))
    curve = calibration.risk_coverage_curve(pairs)
    tool_summary = {}
    for tool, t in sorted(by_tool.items()):
        m = calibration.calibration_metrics(t["pairs"])
        tool_summary[tool] = {
            "routed": t["routed"], "correct": t["correct"],
            "accuracy": round(t["correct"] / t["routed"], 6)
            if t["routed"] else None,
            "ece": m.get("ece"), "mean_confidence": m.get("mean_confidence"),
        }
    return {
        "status": "OK",
        "rows": n,
        "routed": routed,
        "coverage": round(routed / n, 6) if n else 0.0,
        "correct": correct,
        "accuracy_on_routed": round(correct / routed, 6) if routed else None,
        "calibration": cal,
        "risk_at_coverage": rc,
        "risk_coverage_curve": curve,
        "by_tool": tool_summary,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", default=DEFAULT_VAL)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--json", dest="json_out", default="")
    args = ap.parse_args(argv)
    if os.path.exists(args.val):
        with open(args.val, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        dataset = {"path": args.val, "sha256": _sha256(args.val),
                   "rows": len(rows)}
    else:
        print(json.dumps({"status": "INVALID",
                          "reason": "validation data missing: %s" % args.val},
                         indent=2))
        return 2
    router = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.semantic_route')
    report = build_report(rows, router=router, limit=args.limit,
                          batch_size=args.batch_size)
    report["dataset"] = dataset
    try:
        report["policy"] = router.policy()
    except Exception:
        _fell_back()
        report["policy"] = {}
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if report.get("status") == "OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
