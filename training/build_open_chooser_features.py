#!/usr/bin/env python3
"""Build production-feature rows for open-domain chooser calibration.

Uses real reader/ranker/verifier and chooser.features on open synthetic domains
plus open Dory prose rows. No Bible/benchmark data is read.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import choose, engine  # noqa: E402
from organ.grounded.quote import spans  # noqa: E402

OPEN = Path("/data/agent-work/grounded_training/open_data_v2.jsonl")
DORY = Path("/data/agent-work/open_mt/natural_dev/dory/grounded_calib.jsonl")


def _sample(rows, split, n, rng):
    pool = [r for r in rows if r.get("split") == split]
    rng.shuffle(pool)
    return pool[:n]


def _dory_rows():
    rows = [json.loads(l) for l in DORY.read_text().splitlines() if l.strip()]
    out = []
    for i, r in enumerate(rows):
        split = "train" if i < 30 else ("calib" if i < 45 else "holdout")
        out.append({
            "question": r.get("question", ""),
            "context": r.get("context", ""),
            "gold_spans": [{"text": g} for g in (r.get("gold") or [])],
            "domain": "dory",
            "split": split,
            "source": "dory_open",
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data/agent-work/grounded_training/open_chooser_features.jsonl"))
    ap.add_argument("--train-rows", type=int, default=240)
    ap.add_argument("--calib-rows", type=int, default=160)
    ap.add_argument("--holdout-rows", type=int, default=240)
    args = ap.parse_args()
    rng = random.Random(20261229)
    syn = [json.loads(l) for l in OPEN.read_text().splitlines() if l.strip()]
    dory = _dory_rows()
    chosen = []
    for split, n in (("train", args.train_rows), ("calib", args.calib_rows),
                     ("holdout", args.holdout_rows)):
        chosen.extend(_sample(syn, split, n, rng))
    chosen.extend(dory)
    reader, ranker, verifier = engine._models()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nrows = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(chosen):
            q = row.get("question") or ""
            ctx = row.get("context") or ""
            if not q or not ctx:
                continue
            docs = [ctx]
            pool = spans(docs)
            if not pool:
                continue
            sents = [docs[s.src][s.start:s.start + s.length] for s in pool]
            try:
                feats = choose.features(q, docs, pool, reader, ranker, verifier)
            except Exception as exc:
                print("skip", idx, type(exc).__name__, exc, flush=True)
                continue
            golds = [str(g.get("text") if isinstance(g, dict) else g).lower()
                     for g in (row.get("gold_spans") or []) if str(g).strip()]
            labels = [int(any(g in s.lower() for g in golds)) if golds else 0 for s in sents]
            rid = f"{row.get('split')}-{row.get('domain')}-{idx}"
            for s, f, y in zip(sents, feats, labels):
                fh.write(json.dumps({
                    "split": row.get("split"), "domain": row.get("domain"),
                    "source": row.get("source", "synthetic"), "row_id": rid,
                    "question": q, "sentence": s, "features": f, "label": y,
                    "gold": golds,
                }) + "\n")
            nrows += 1
            if idx % 50 == 0:
                print("processed", idx, "/", len(chosen), flush=True)
    print("rows", nrows, "wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
