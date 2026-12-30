#!/usr/bin/env python3
"""Build production chooser feature rows for open_data_v3 train/calib splits."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organ.grounded import choose, engine  # noqa: E402
from training import firewall  # noqa: E402
from organ.grounded.quote import spans  # noqa: E402

DATA = Path("/data/agent-work/grounded_training/open_data_v3.jsonl")
OUT = Path("/data/agent-work/grounded_training/open_v3_chooser_features.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--splits", default="train,calib")
    ap.add_argument("--rows-per-split", type=int, default=120)
    ap.add_argument("--candidate", type=Path, default=None)
    args = ap.parse_args()
    data = firewall.assert_open_path(args.data, "feature build")
    splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    if "final" in splits:
        raise SystemExit("final split is untouched until candidate freeze")
    rows = [json.loads(line) for line in data.read_text().splitlines() if line.strip()]
    for row in rows:
        firewall.assert_open_row(row, "feature build")
    rng = random.Random(20261230)
    chosen = []
    for split in sorted(splits):
        pool = [r for r in rows if r.get("split") == split]
        rng.shuffle(pool)
        chosen.extend(pool[:args.rows_per_split])
    if args.candidate is not None:
        from model import rust_encoder
        base = args.candidate
        rust_encoder.MODELS = base / "models" / "rust"
        if (base / "onnx").exists():
            rust_encoder.ONNX_ROOT = base / "onnx"
        choose.VERIFIER = base / "models_rust_new" / "verifier"
        engine._models.cache_clear()
    reader, ranker, verifier = engine._models()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    made = 0
    with args.out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(chosen):
            q = str(row.get("question") or "")
            ctx = str(row.get("context") or "")
            if not q or not ctx:
                continue
            docs = [ctx]
            pool = spans(docs)
            if not pool:
                continue
            sents = [docs[s.src][s.start:s.start + s.length] for s in pool]
            feats = choose.features(q, docs, pool, reader, ranker, verifier)
            golds = [str(g.get("text") if isinstance(g, dict) else g).lower()
                     for g in (row.get("gold_spans") or []) if str(g).strip()]
            labels = [int(any(g in s.lower() for g in golds)) if golds else 0 for s in sents]
            rid = f"{row.get('split')}-{row.get('domain')}-{idx}"
            kind = "answerable" if golds else "unanswerable"
            for s, feature, label in zip(sents, feats, labels):
                fh.write(json.dumps({
                    "split": row.get("split"),
                    "domain": row.get("domain"),
                    "source": row.get("source", "synthetic"),
                    "row_id": rid,
                    "document_id": row.get("document_id"),
                    "template_family": row.get("template_family"),
                    "fact_key": row.get("fact_key"),
                    "negative": row.get("negative"),
                    "row_kind": kind,
                    "question": q,
                    "sentence": s,
                    "features": feature,
                    "label": label,
                    "gold": golds,
                }, ensure_ascii=False) + "\n")
            made += 1
            if idx and idx % 50 == 0:
                print("processed", idx, "/", len(chosen), flush=True)
    print("rows", made, "wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
