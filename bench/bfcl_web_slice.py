#!/usr/bin/env python3
"""Run one slice of a BFCL v4 web category and save its rows.

The official entry point has no row-offset flag.  Long web runs are split
here so each process stays below the harness background-job time limit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tool_system"))

import bfcl_v4_official as V4  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, choices=V4.WEB_SEARCH)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    V4.V3._prepare_bfcl()
    V4.install_v4_checker_shims()
    V4.V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults
    snapshot_mock_defaults()
    directory = V4.data_dir()
    entries = V4.load_instances(V4.dataset_path(args.category, directory))
    possible = V4.load_possible_list(args.category, directory)
    end = args.end or len(entries)
    got = V4.run_web_search(
        args.category, entries[args.start:end], possible[args.start:end],
        limit=0)
    payload = {
        "category": args.category,
        "start": args.start,
        "end": end,
        "summary": {k: v for k, v in got.items() if k != "rows"},
        "rows": got["rows"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("WROTE %s correct=%d total=%d errors=%s"
          % (out, got["correct_count"], got["total_count"],
             got["error_types"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
