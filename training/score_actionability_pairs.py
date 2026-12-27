#!/usr/bin/env python3
"""Attach pair-encoder relevance features to actionability JSONL rows."""
from __future__ import annotations
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from organ.actionability_head import pair_scores  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):
            r = dict(r)
            r["pair_scores"] = pair_scores(r.get("query", ""), r.get("tools") or [])
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if (i + 1) % 1000 == 0:
                print(f"{i + 1}/{len(rows)} {time.time() - t0:.1f}s", flush=True)
    print(json.dumps({"rows": len(rows), "out": args.out,
                      "elapsed_sec": round(time.time() - t0, 1)}))

if __name__ == "__main__":
    main()
