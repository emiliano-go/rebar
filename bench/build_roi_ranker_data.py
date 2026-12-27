#!/usr/bin/env python3
"""Build (query, coarse-ROI paragraph, label) pairs for the ROI ranker.

ROIs in the deployed pipeline are ~1000-char DOM regions from
betterhtmlchunking.  The closest open-data proxy is a MuSiQue paragraph
(200-400 words).  For every hop query (and every raw chain question):
- positive = the supporting paragraph for that hop
- negatives = up to 3 non-supporting paragraphs of the same chain (hard)
  + 5 paragraphs sampled from other chains (distractor)
Chains whose ids appear in the query-rewriter validation file are held out
for validation, never training.  No BFCL text is read.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
from build_query_rewriter_data import hop_query  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chains", default="data/open_musique/chains_all.jsonl")
    ap.add_argument("--val-chains",
                    default="data/open_plan/rewriter_train_val.jsonl")
    ap.add_argument("--out-train",
                    default="data/open_plan/roi_ranker_train.jsonl")
    ap.add_argument("--out-val",
                    default="data/open_plan/roi_ranker_train_val.jsonl")
    ap.add_argument("--max-pairs", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    val_chain_ids = {str(json.loads(l).get("row_id") or json.loads(l).get("chain_id")).rsplit(":", 1)[0]
                     for l in open(args.val_chains)}
    chains = [json.loads(l) for l in open(args.chains)]
    rng.shuffle(chains)
    train_chains = [c for c in chains if str(c["id"]) not in val_chain_ids]
    val_chains = [c for c in chains if str(c["id"]) in val_chain_ids]
    # Pool of distractor paragraphs from other chains.
    all_paras = []
    for c in chains:
        for p in c.get("paragraphs") or []:
            t = norm(p.get("paragraph_text"))
            if len(t) > 80:
                all_paras.append(t)

    def build(chains_list, out_path, max_pairs, chain_pool):
        rows = []
        for c in chains_list:
            dec = c.get("question_decomposition") or []
            paras = [norm(p.get("paragraph_text")) for p in
                     (c.get("paragraphs") or [])]
            sup = [p.get("is_supporting") for p in c.get("paragraphs") or []]
            if not paras or not dec:
                continue
            for i, d in enumerate(dec):
                answers = [str((x.get("answer") or "")).strip() for x in dec]
                if not all(answers):
                    break
                resolved = answers[:i]
                qs = [hop_query(d, i, resolved)]
                if i == 0:
                    qs.append(str(c.get("question") or ""))
                for q in qs:
                    q = norm(q)
                    if not q:
                        continue
                    pos_idx = None
                    try:
                        pos_idx = int(d.get("paragraph_support_idx"))
                    except (TypeError, ValueError):
                        pos_idx = None
                    if pos_idx is None or not (0 <= pos_idx < len(paras)):
                        pos_idx = next((k for k, s in enumerate(sup) if s), None)
                    if pos_idx is None or not paras[pos_idx]:
                        continue
                    rows.append({"chain_id": str(c["id"]), "hop": i,
                                 "query": q, "passage": paras[pos_idx],
                                 "is_positive": 1})
                    negs = [k for k in range(len(paras))
                            if k != pos_idx and paras[k]]
                    rng.shuffle(negs)
                    for k in negs[:3]:
                        rows.append({"chain_id": str(c["id"]), "hop": i,
                                     "query": q, "passage": paras[k],
                                     "is_positive": 0})
                    for _ in range(5):
                        if chain_pool:
                            rows.append({
                                "chain_id": str(c["id"]), "hop": i,
                                "query": q,
                                "passage": rng.choice(chain_pool),
                                "is_positive": 0})
        rng.shuffle(rows)
        rows = rows[:max_pairs]
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        pos = sum(int(r["is_positive"]) for r in rows)
        print("WROTE %s pairs=%d pos=%d" % (out_path, len(rows), pos))

    build(train_chains, args.out_train, args.max_pairs, all_paras)
    build(val_chains, args.out_val, max(1000, args.max_pairs // 10), all_paras)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
