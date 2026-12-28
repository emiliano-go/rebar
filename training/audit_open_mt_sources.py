"""Audit open-only MT training rows against the BFCL eval firewall."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name

ALLOWED_SOURCES = {"apigen-mt", "open-single", "synthetic-open"}


def function_names(row: dict) -> set[str]:
    names = set()
    for fn in row.get("functions") or row.get("tools") or []:
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]))
    return names


def audit(paths: list[str], eval_data: str | None = None) -> dict:
    exclude = bfcl_eval_function_names(eval_data)
    reverse = {sanitize_tool_name(n): n for n in exclude}
    report = {"files": [], "rows": 0, "kept": 0, "rejected": 0,
              "eval_overlap": 0, "sources": Counter(), "reasons": Counter()}
    for path in paths:
        counts = {"rows": 0, "rejected": 0}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                report["rows"] += 1
                counts["rows"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    report["rejected"] += 1
                    counts["rejected"] += 1
                    report["reasons"]["bad_json"] += 1
                    continue
                source = str(row.get("source") or "")
                report["sources"][source] += 1
                if source not in ALLOWED_SOURCES:
                    report["rejected"] += 1
                    counts["rejected"] += 1
                    report["reasons"]["source_not_allowed"] += 1
                    continue
                names = function_names(row)
                hit = sorted(
                    names & exclude
                    | {n for n in names
                       if sanitize_tool_name(n) in reverse})
                if hit:
                    report["rejected"] += 1
                    counts["rejected"] += 1
                    report["eval_overlap"] += 1
                    report["reasons"]["eval_function_overlap"] += 1
                    continue
                report["kept"] += 1
        report["files"].append({"path": path, **counts})
    report["sources"] = dict(report["sources"])
    report["reasons"] = dict(report["reasons"])
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data",
                    default=os.environ.get("REBAR_BFCL_DATA"))
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    report = audit(args.rows, args.eval_data)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n", encoding="utf-8")
    return 0 if report["rejected"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
