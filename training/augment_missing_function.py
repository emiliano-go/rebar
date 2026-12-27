"""Build missing-function abstention rows from open controller data.

For each single-call open row, remove the called tool from the offered set,
clear the gold calls, and label the turn no_call.  This is synthetic open
data only: no BFCL rows are read or used.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name


def augment_row(row: dict, exclude: set[str] | None = None) -> dict | None:
    calls = row.get("calls") or []
    if len(calls) != 1:
        return None
    target = str((calls[0] or {}).get("name") or "")
    if not target:
        return None
    functions = [fn for fn in (row.get("functions") or [])
                 if isinstance(fn, dict)]
    names = {str(fn.get("name") or "") for fn in functions}
    if target not in names:
        return None
    exclude = exclude or set()
    reverse = {sanitize_tool_name(n) for n in exclude}
    remaining = [
        fn for fn in functions
        if str(fn.get("name") or "") != target
        and str(fn.get("name") or "") not in exclude
        and sanitize_tool_name(str(fn.get("name") or "")) not in reverse
    ]
    if not remaining:
        return None
    out = dict(row)
    out["functions"] = remaining
    out["calls"] = []
    out["dependencies"] = []
    out["arg_sources"] = []
    out["mutating"] = []
    out["mode"] = "missing_function"
    out["mode_target"] = 3
    out["source"] = str(row.get("source") or "open") + "+missing-function"
    out["missing_tools"] = [target]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-data", default="")
    args = ap.parse_args()

    exclude = bfcl_eval_function_names(args.eval_data) if args.eval_data else set()
    stats = Counter()
    out_rows = []
    with open(args.out, "w", encoding="utf-8") as fo:
        for path in args.rows:
            with open(path, encoding="utf-8") as fi:
                for line in fi:
                    if not line.strip():
                        continue
                    stats["read"] += 1
                    try:
                        row = json.loads(line)
                    except Exception:
                        stats["bad_json"] += 1
                        continue
                    new = augment_row(row, exclude)
                    if new is None:
                        stats["skipped"] += 1
                        continue
                    out_rows.append(new)
                    fo.write(json.dumps(new, ensure_ascii=False) + "\n")
                    stats["written"] += 1
                    if args.limit and len(out_rows) >= args.limit:
                        break
            if args.limit and len(out_rows) >= args.limit:
                break
    report = {"rows": len(out_rows), "stats": dict(stats),
              "out": str(Path(args.out))}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
