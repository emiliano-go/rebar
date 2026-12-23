#!/usr/bin/env python3
"""Assemble the vision/OCR benchmark table from one or more run JSONs.

Each ``--result NAME=PATH`` names a run (``baseline``, ``after``) whose file
is what ``run_vision.py`` wrote. The markdown table is the human summary and
the JSON keeps every per-item row so a number can be traced back to a page.
"""
from __future__ import annotations

import argparse
import json
import os


def _pct(v):
    return "-" if v is None else f"{100 * float(v):.2f}%"


def _row(name, block):
    lat = (block or {}).get("latency_ms") or {}
    return {
        "run": name,
        "n": (block or {}).get("n"),
        "headline": (block or {}).get("anls", (block or {}).get(
            "official_relaxed", (block or {}).get(
                "accuracy", (block or {}).get(
                    "top1", (block or {}).get("mean_field_exact"))))),
        "latency_p50": lat.get("p50"),
        "latency_p95": lat.get("p95"),
        "peak_rss_mb": (block or {}).get("peak_rss_mb"),
    }


def _numeric(v):
    try:
        float(str(v).replace(",", "").replace("%", ""))
        return True
    except ValueError:
        return False


def _breakdowns(runs):
    """Where a score comes from, when the run kept its per-item rows."""
    lines = []
    for name, run in runs.items():
        doc = run.get("docvqa") or {}
        items = doc.get("items") or []
        if items:
            by = {}
            for r in items:
                for t in (r.get("question_types") or ["?"]):
                    by.setdefault(t, []).append(r.get("anls") or 0.0)
            lines.append(f"### DocVQA by question type - {name}")
            lines.append("")
            lines.append("| type | n | ANLS |")
            lines.append("|---|---:|---:|")
            for t, vals in sorted(by.items(), key=lambda kv: -len(kv[1])):
                lines.append(f"| {t} | {len(vals)} | {_pct(sum(vals) / len(vals))} |")
            lines.append("")
        chart = run.get("chartqa") or {}
        citems = chart.get("items") or []
        if citems:
            groups = {
                "numeric gold": [r for r in citems if r.get("gold") and _numeric(r["gold"][0])],
                "text gold": [r for r in citems if r.get("gold") and not _numeric(r["gold"][0])],
                "human split": [r for r in citems if r.get("human")],
                "machine split": [r for r in citems if not r.get("human")],
            }
            lines.append(f"### ChartQA official relaxed by answer kind - {name}")
            lines.append("")
            lines.append("| group | n | official relaxed |")
            lines.append("|---|---:|---:|")
            for g, rows in groups.items():
                if rows:
                    lines.append(f"| {g} | {len(rows)} | "
                                 f"{_pct(sum(r.get('official') or 0 for r in rows) / len(rows))} |")
            lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", action="append", default=[],
                    metavar="NAME=PATH", help="a run to include")
    ap.add_argument("--out-md", default="/data/agent-work/tmp/vision_ocr_bench_results.md")
    ap.add_argument("--out-json", default="/data/agent-work/tmp/vision_ocr_bench_results.json")
    args = ap.parse_args()
    runs = {}
    for spec in args.result:
        name, _, path = spec.partition("=")
        with open(path, encoding="utf-8") as fh:
            runs[name] = json.load(fh)

    tasks = [("DocVQA", "docvqa"), ("ChartQA", "chartqa"),
             ("CIFAR-100 zero-shot", "cifar100_zero_shot"),
             ("OCRBench", "ocrbench"), ("SROIE receipts", "sroie")]
    lines = ["# Vision / OCR benchmark results", "",
             "Protocol: `bench/multibench/run_vision.py`; DocVQA ANLS and "
             "ChartQA official relaxed accuracy use the official metrics, "
             "CIFAR-100 is zero-shot top-1, OCRBench is normalized exact "
             "match, SROIE is mean per-field exact match.", ""]
    for title, key in tasks:
        present = [(name, run.get(key)) for name, run in runs.items()
                   if isinstance(run.get(key), dict) and "skipped" not in run[key]]
        if not present:
            continue
        lines.append(f"## {title}")
        lines.append("")
        if key == "chartqa":
            lines.append("| run | n | exact | relaxed | official relaxed | human | machine | abstain | p50 ms | p95 ms |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for name, b in present:
                lines.append(
                    f"| {name} | {b.get('n')} | {_pct(b.get('exact_match'))} "
                    f"| {_pct(b.get('relaxed_accuracy'))} | {_pct(b.get('official_relaxed'))} "
                    f"| {_pct(b.get('official_human'))} | {_pct(b.get('official_machine'))} "
                    f"| {_pct(b.get('abstain_rate'))} "
                    f"| {b.get('latency_ms', {}).get('p50')} | {b.get('latency_ms', {}).get('p95')} |")
        elif key == "ocrbench":
            lines.append("| run | n | accuracy | OCR line recall | p50 ms |")
            lines.append("|---|---:|---:|---:|---:|")
            for name, b in present:
                lines.append(f"| {name} | {b.get('n')} | {_pct(b.get('accuracy'))} "
                             f"| {_pct(b.get('ocr_line_recall'))} "
                             f"| {b.get('latency_ms', {}).get('p50')} |")
        elif key == "sroie":
            lines.append("| run | n | company | date | address | total | mean |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for name, b in present:
                f = b.get("field_exact") or {}
                lines.append(f"| {name} | {b.get('n')} | {_pct(f.get('company'))} "
                             f"| {_pct(f.get('date'))} | {_pct(f.get('address'))} "
                             f"| {_pct(f.get('total'))} | {_pct(b.get('mean_field_exact'))} |")
        else:
            metric = "ANLS" if key == "docvqa" else "top-1"
            lines.append(f"| run | n | {metric} | abstain | p50 ms | p95 ms |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for name, b in present:
                val = b.get("anls") if key == "docvqa" else b.get("top1")
                lines.append(f"| {name} | {b.get('n')} | {_pct(val)} "
                             f"| {_pct(b.get('abstain_rate'))} "
                             f"| {b.get('latency_ms', {}).get('p50')} "
                             f"| {b.get('latency_ms', {}).get('p95')} |")
        lines.append("")

    lines.extend(_breakdowns(runs))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
    with open(args.out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(runs, fh, ensure_ascii=False, indent=1)
    print("wrote", args.out_md, "and", args.out_json)


if __name__ == "__main__":
    main()
