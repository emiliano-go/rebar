#!/usr/bin/env python3
"""Merge BFCL v4 web slices into the official adapter report shape."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tool_system"))

import bfcl_v4_official as V4  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", required=True)
    ap.add_argument("--json", default="bench/web_rerun/full.json")
    ap.add_argument("--md", default="bench/web_rerun/full.md")
    args = ap.parse_args()

    grouped = {}
    for path in args.parts:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        grouped.setdefault(payload["category"], []).extend(payload["rows"])

    categories = {}
    for category, rows in grouped.items():
        rows.sort(key=lambda r: int(str(r["id"]).rsplit("_", 1)[-1]))
        correct = sum(1 for r in rows if r.get("valid"))
        primary = sum(1 for r in rows if r.get("primary_valid"))
        errors = {}
        for row in rows:
            if not row.get("valid"):
                key = row.get("error_type") or "unknown"
                errors[key] = errors.get(key, 0) + 1
        categories[category] = {
            "category": category,
            "accuracy": correct / max(1, len(rows)),
            "correct_count": correct,
            "primary_correct_count": primary,
            "total_count": len(rows),
            "instances_with_calls": sum(1 for r in rows if r.get("sources")),
            "latency_s": round(sum(float(r.get("latency_s") or 0)
                                   for r in rows), 1),
            "error_types": dict(sorted(errors.items(),
                                       key=lambda kv: -kv[1])),
            "rows": rows,
        }
    payload = {
        "model": V4.V3.MODEL_NAME,
        "benchmark": "BFCL v4",
        "data_dir": V4.data_dir(),
        "limit": 0,
        "categories": categories,
        "unsupported": {},
        "sections": {},
        "config": {k: __import__("os").environ.get(k) for k in (
            "REBAR_BFCL_FUNCTION_PLANNER",
            "REBAR_BFCL_SCHEMA_DECODER_MODE",
            "REBAR_FUNCTION_PLANNER_CKPT",
            "REBAR_FASTPATH_LIB")},
        "rows": {k: v.pop("rows") for k, v in categories.items()},
    }
    V4.finalize_payload(payload)
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    if args.md:
        V4.write_markdown(payload, args.md)
    print("WROTE", out_json)
    for category, item in payload["categories"].items():
        if "correct_count" not in item:
            continue
        print("CATEGORY %-24s %d/%d = %.2f%% primary=%d"
              % (category, item["correct_count"], item["total_count"],
                 100.0 * item["accuracy"], item["primary_correct_count"]))
    for name in ("web_search", "agentic", "overall"):
        print(name, payload["sections"].get(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
