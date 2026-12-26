#!/usr/bin/env python3
"""Prepare BFCL web prompts and score subagent answers.

The LLM dispatch itself is done by the harness (one subagent per question).
This script keeps the benchmark side reproducible: it writes the question
prompts, then scores the returned selected-answer strings with the official
BFCL web checker.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tool_system"))

import bfcl_v4_official as V4  # noqa: E402
from organ.web_agent_prompt import build_web_agent_prompt  # noqa: E402


def _setup() -> None:
    V4.V3._prepare_bfcl()
    V4.install_v4_checker_shims()
    V4.V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults
    snapshot_mock_defaults()


def _category(cat: str) -> str:
    return {
        "base": "web_search_base",
        "no_snippet": "web_search_no_snippet",
    }[cat]


def _tasks(cat: str, start: int, end: int) -> list[dict]:
    category = _category(cat)
    entries = V4.load_instances(V4.dataset_path(category, V4.data_dir()))
    if end <= 0:
        end = len(entries)
    out = []
    for entry in entries[start:end]:
        q = V4.V3.user_text(entry)
        out.append({
            "id": entry["id"],
            "category": category,
            "question": q,
            "prompt": build_web_agent_prompt(q),
        })
    return out


def cmd_make(args: argparse.Namespace) -> int:
    _setup()
    tasks = []
    if args.category in ("both", "base", "no_snippet"):
        tasks.extend(_tasks("base", args.start, args.end)
                     if args.category in ("both", "base") else [])
        tasks.extend(_tasks("no_snippet", args.start, args.end)
                     if args.category in ("both", "no_snippet") else [])
    Path(args.out).write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", args.out, "tasks=", len(tasks))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    _setup()
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    if isinstance(results, dict):
        results = results.get("rows") or results.get("results") or []
    possible = {
        "web_search_base": V4.load_possible_list(
            "web_search_base", V4.data_dir()),
        "web_search_no_snippet": V4.load_possible_list(
            "web_search_no_snippet", V4.data_dir()),
    }
    by_id = {}
    for cat, rows in possible.items():
        for i, row in enumerate(rows):
            by_id[(cat, "web_search_%d" % i)] = row
    # The benchmark ids are not always a simple index for both categories;
    # build from the official entry order instead.
    id_to_gold = {}
    for cat, rows in possible.items():
        entries = V4.load_instances(V4.dataset_path(cat, V4.data_dir()))
        for entry, gold in zip(entries, rows):
            id_to_gold[(cat, entry["id"])] = gold

    checker = V4._official_agentic_checker()
    counts = {}
    detail = []
    for row in results:
        category = str(row.get("category") or "")
        rid = str(row.get("id") or "")
        answer = str(row.get("answer") or "").strip()
        gold = id_to_gold.get((category, rid), [])
        ok = bool(checker(answer, gold).get("valid"))
        exact = False
        if gold:
            norm = answer.lower().strip().strip(".")
            exact = any(norm == str(g).lower().strip().strip(".")
                        for g in gold)
        key = category
        item = counts.setdefault(key, {"correct": 0, "exact": 0, "total": 0})
        item["total"] += 1
        item["correct"] += 1 if ok else 0
        item["exact"] += 1 if exact else 0
        detail.append({
            "id": rid, "category": category, "answer": answer,
            "gold": gold, "valid": ok, "exact": exact,
            "sources": row.get("sources") or [],
        })
    total = sum(x["total"] for x in counts.values())
    correct = sum(x["correct"] for x in counts.values())
    exact = sum(x["exact"] for x in counts.values())
    payload = {
        "counts": counts, "total": total, "correct": correct,
        "exact": exact, "accuracy": correct / max(1, total),
        "exact_accuracy": exact / max(1, total), "rows": detail,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.out_md:
        lines = [
            "# BFCL v4 web subagent results", "",
            "| Category | Checker | Exact | Total |",
            "|---|---:|---:|---:|",
        ]
        for cat, item in sorted(counts.items()):
            lines.append("| %s | %d/%d | %d/%d | %d |" % (
                cat, item["correct"], item["total"], item["exact"],
                item["total"], item["total"]))
        lines += ["", "**Combined:** %d/%d = %.2f%% checker, %d/%d = %.2f%% exact"
                  % (correct, total, 100.0 * correct / max(1, total),
                     exact, total, 100.0 * exact / max(1, total)), ""]
        Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"counts": counts, "correct": correct,
                      "total": total, "accuracy": correct / max(1, total),
                      "exact": exact,
                      "exact_accuracy": exact / max(1, total)}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make-tasks")
    mk.add_argument("--category", choices=("base", "no_snippet", "both"),
                    default="both")
    mk.add_argument("--start", type=int, default=0)
    mk.add_argument("--end", type=int, default=0)
    mk.add_argument("--out", required=True)
    mk.set_defaults(func=cmd_make)
    sc = sub.add_parser("score")
    sc.add_argument("--results", required=True)
    sc.add_argument("--out-json", required=True)
    sc.add_argument("--out-md", default="")
    sc.set_defaults(func=cmd_score)
    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
