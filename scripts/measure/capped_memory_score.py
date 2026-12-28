"""Recompute BFCL v4 memory accuracy with a length cap on the answer.

An answer counts only if the row is valid AND its answer is at most CAP characters
(default 200, Python str length). The official score is reported beside it.

Input: a BFCL v4 result JSON. Either a full payload (`rows` maps category -> list)
or a single-category slice payload (`rows` is a list and `category` is set).
With no path, the newest *.json under /data/agent-work/rebar-showcase/bfcl/ is used.

Usage: python scripts/measure/capped_memory_score.py [PATH] [--cap 200]
       [--category memory_kv ...] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_DIR = Path("/data/agent-work/rebar-showcase/bfcl")
DEFAULT_CAP = 200


def newest_json(directory: Path) -> Path:
    if not directory.is_dir():
        raise SystemExit("capped_memory_score: %s does not exist; pass a path" % directory)
    found = sorted(directory.rglob("*.json"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit("capped_memory_score: no *.json under %s; pass a path" % directory)
    return found[-1]


def category_rows(payload: dict, wanted: list[str] | None) -> dict[str, list[dict]]:
    """Map category -> rows for the memory categories (or the requested ones)."""
    rows = payload.get("rows")
    if isinstance(rows, dict):
        groups = {k: v for k, v in rows.items() if isinstance(v, list)}
    elif isinstance(rows, list):
        groups = {str(payload.get("category") or "unknown"): rows}
    else:
        raise SystemExit("capped_memory_score: payload has no rows")
    if wanted:
        missing = [c for c in wanted if c not in groups]
        if missing:
            raise SystemExit("capped_memory_score: no rows for %s" % ", ".join(missing))
        return {c: groups[c] for c in wanted}
    picked = {k: v for k, v in groups.items() if "memory" in k.lower()}
    if not picked:
        raise SystemExit("capped_memory_score: no memory categories in this file")
    return picked


def score(rows: list[dict], cap: int) -> dict:
    total = len(rows)
    official = capped = over_cap_valid = missing_answer = 0
    for row in rows:
        valid = bool(row.get("valid"))
        official += valid
        answer = row.get("answer")
        if answer is None:
            missing_answer += 1
            continue
        if not isinstance(answer, str):
            raise SystemExit("capped_memory_score: answer is not a string in row %s"
                             % row.get("id"))
        if valid and len(answer) <= cap:
            capped += 1
        elif valid:
            over_cap_valid += 1
    return {
        "total": total,
        "official_correct": official,
        "official_accuracy": official / total if total else None,
        "capped_correct": capped,
        "capped_accuracy": capped / total if total else None,
        "valid_over_cap": over_cap_valid,
        "missing_answer": missing_answer,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("path", nargs="?", help="result JSON; default newest under bfcl/")
    p.add_argument("--cap", type=int, default=DEFAULT_CAP)
    p.add_argument("--category", action="append")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    path = Path(args.path) if args.path else newest_json(DEFAULT_DIR)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit("capped_memory_score: %s is not JSON: %s" % (path, exc)) from exc
    groups = category_rows(payload, args.category)
    result = {"file": str(path), "cap": args.cap, "categories": {}}
    all_rows: list[dict] = []
    for name, rows in groups.items():
        result["categories"][name] = score(rows, args.cap)
        all_rows.extend(rows)
    result["overall"] = score(all_rows, args.cap)
    if args.json:
        json.dump(result, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    print("file: %s  cap: %d chars" % (path, args.cap))
    for name, s in list(result["categories"].items()) + [("ALL", result["overall"])]:
        print("%-18s n=%-4d official=%6.2f%%  capped=%6.2f%%  valid_over_cap=%d  "
              "missing_answer=%d" % (name, s["total"], 100 * (s["official_accuracy"] or 0),
                                     100 * (s["capped_accuracy"] or 0),
                                     s["valid_over_cap"], s["missing_answer"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
