#!/usr/bin/env python3
"""Fetch MuSiQue train chains (open data, decompositions included)."""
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
        "dataset": "dgslibisey/MuSiQue",
        "config": "default",
        "split": "train",
        "offset": offset,
        "length": length,
    })
    req = urllib.request.Request(
        API + "?" + query,
        headers={"User-Agent": "rebar-rewriter-data/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=12000)
    ap.add_argument("--start-offset", type=int, default=0)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--out",
                    default="data/open_musique/chains_train.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = 0
    answerable = 0
    with open(args.out, "w") as f:
        for offset in range(args.start_offset,
                           args.start_offset + args.rows, args.batch):
            payload = None
            for attempt in range(4):
                try:
                    payload = fetch(
                        offset, min(
                            args.batch,
                            args.start_offset + args.rows - offset))
                    break
                except Exception as exc:
                    print("retry offset %d: %s" % (offset, exc),
                          flush=True)
                    time.sleep(2 * (attempt + 1))
            if not payload:
                continue
            for item in payload.get("rows") or []:
                row = item.get("row") or {}
                rec = {
                    "id": row.get("id"),
                    "question": row.get("question"),
                    "answer": row.get("answer"),
                    "answerable": row.get("answerable"),
                    "question_decomposition":
                        row.get("question_decomposition"),
                    "paragraphs": row.get("paragraphs"),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
                if rec["answerable"]:
                    answerable += 1
            if (offset - args.start_offset) % 1000 == 0:
                print("fetched %d (answerable %d)" % (n, answerable),
                      flush=True)
    print("WROTE %s rows=%d answerable=%d" % (
        args.out, n, answerable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
