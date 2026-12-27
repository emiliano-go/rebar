#!/usr/bin/env python3
"""Fetch open HotpotQA train rows with paragraphs for reader training."""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request


API = "https://datasets-server.huggingface.co/rows"


def fetch(offset: int, length: int):
    query = urllib.parse.urlencode({
        "dataset": "hotpotqa/hotpot_qa",
        "config": "distractor",
        "split": "train",
        "offset": offset,
        "length": length,
    })
    req = urllib.request.Request(
        API + "?" + query,
        headers={"User-Agent": "rebar-reader-data/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--out", default="data/open_hotpotqa/reader_train.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = 0
    with open(args.out, "w") as f:
        for offset in range(0, args.rows, args.batch):
            payload = None
            for attempt in range(4):
                try:
                    payload = fetch(offset, min(args.batch, args.rows - offset))
                    break
                except Exception as exc:
                    print("retry offset %d: %s" % (offset, exc), flush=True)
                    time.sleep(2 * (attempt + 1))
            if not payload:
                continue
            for item in payload.get("rows") or []:
                row = item.get("row") or {}
                f.write(json.dumps({
                    "id": row.get("id"),
                    "question": row.get("question"),
                    "answer": row.get("answer"),
                    "type": row.get("type"),
                    "level": row.get("level"),
                    "supporting_facts": row.get("supporting_facts"),
                    "context": row.get("context"),
                }, ensure_ascii=False) + "\n")
                n += 1
            print("fetched %d" % n, flush=True)
    print("WROTE %s rows=%d" % (args.out, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
