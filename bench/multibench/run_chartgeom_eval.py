#!/usr/bin/env python3
"""Chart-geometry organ evaluation over the full released chart shards.

Runs the vision organ (``organ.visual_organ.analyze_image``) over the whole
ChartQA validation split (1,920 items) and the local DocVQA validation shard,
then reports the metrics the chart organ is judged by:

  ChartQA   exact match, substring-relaxed accuracy and the official
            relaxed metric (exact, or 5% numeric tolerance on the human
            split), split by human/machine.
  DocVQA    ANLS overall and on the chart-question subset, plus abstention.

The point of the script is the before/after pair: run it once with the chart
geometry flag off (the OCR-text baseline) and once with it on, same cache,
same data, and diff the two JSON files.

  python3 bench/multibench/run_chartgeom_eval.py --out /tmp/before.json
  REBAR_CHART_GEOM=1 python3 bench/multibench/run_chartgeom_eval.py --out /tmp/after.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_vision as R  # noqa: E402


def _pct(x):
    return round(100.0 * float(x or 0.0), 2)


def chartqa_summary(run):
    out = {
        "n": run.get("n"),
        "exact_match_pct": _pct(run.get("exact_match")),
        "relaxed_pct": _pct(run.get("relaxed_accuracy")),
        "official_relaxed_pct": _pct(run.get("official_relaxed")),
        "official_human_pct": _pct(run.get("official_human")),
        "official_machine_pct": _pct(run.get("official_machine")),
        "abstain_pct": _pct(run.get("abstain_rate")),
        "relaxed_answered_pct": _pct(run.get("relaxed_answered")),
        "latency_ms": run.get("latency_ms"),
    }
    return out


def docvqa_summary(run):
    items = run.get("items") or []

    def is_chart(item):
        types = [str(t).lower() for t in (item.get("question_types") or [])]
        return any(k in t for t in types
                   for k in ("chart", "figure", "diagram", "graph"))

    def agg(rows):
        n = len(rows)
        if not n:
            return {"n": 0, "anls_pct": 0.0, "abstain_pct": 0.0}
        return {
            "n": n,
            "anls_pct": round(100.0 * sum(r["anls"] for r in rows) / n, 2),
            "abstain_pct": round(
                100.0 * sum(1 for r in rows if r.get("abstained")) / n, 2),
        }

    chart = [r for r in items if is_chart(r)]
    other = [r for r in items if not is_chart(r)]
    return {
        "n": run.get("n"),
        "overall": agg(items),
        "chart": agg(chart),
        "non_chart": agg(other),
        "latency_ms": run.get("latency_ms"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--chartqa-limit", type=int, default=1920)
    ap.add_argument("--docvqa-limit", type=int, default=892)
    ap.add_argument("--prefill-workers", type=int, default=8)
    ap.add_argument("--skip-chartqa", action="store_true")
    ap.add_argument("--skip-docvqa", action="store_true")
    args = ap.parse_args()

    R._PREFILL_WORKERS = args.prefill_workers
    out = {
        "flag": {
            "REBAR_CHART_GEOM": os.environ.get("REBAR_CHART_GEOM", ""),
            "REBAR_VISION_VQA": os.environ.get("REBAR_VISION_VQA", ""),
            "REBAR_VISION_CHART": os.environ.get("REBAR_VISION_CHART", ""),
        },
    }
    if not args.skip_chartqa:
        run = R.run_chartqa(args.chartqa_limit)
        out["chartqa"] = {"summary": chartqa_summary(run), "raw": run}
    if not args.skip_docvqa:
        run = R.run_docvqa(args.docvqa_limit)
        out["docvqa"] = {"summary": docvqa_summary(run), "raw": run}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: v.get("summary") for k, v in out.items()
                      if isinstance(v, dict)}, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
