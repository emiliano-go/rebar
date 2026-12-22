"""Download permissive open datasets (CC-BY-SA 4.0) and convert them into the
unified 4-head JSONL format for `training/run_discriminative_pipeline.py`.

Sources (all permissive open licenses, zero proprietary data):
  - `rajpurkar/squad_v2` (CC-BY-SA 4.0):
      * `span`   : balanced 50% answerable verbatim spans + 50% real unanswerable hard negatives
      * `rerank` : positive (question, answerable paragraph) vs hard-negative (same-article/unanswerable)
  - `stanfordnlp/snli` (CC-BY-SA 4.0):
      * `nli`    : (premise, hypothesis) -> 0=entails, 1=contradicts, 2=insufficient
  - `training/build_distill_corpus.py` (MIT):
      * `tool`   : description-conditioned everyday tool routing
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from datasets import load_dataset

from training.build_distill_corpus import generate_multitask_records, write_jsonl


def _build_squad_records(split_ds, n_span: int, n_rerank: int, rng: random.Random) -> List[Dict]:
    ans_rows = []
    unans_rows = []
    by_title: Dict[str, List[str]] = defaultdict(list)

    for row in split_ds:
        ctx = row["context"]
        q = row["question"]
        title = row.get("title", "")
        by_title[title].append(ctx)
        answers = row["answers"]
        if answers["text"]:
            a_text = answers["text"][0]
            c0 = int(answers["answer_start"][0])
            c1 = c0 + len(a_text)
            if ctx[c0:c1] == a_text:
                ans_rows.append((title, q, ctx, c0, c1, a_text))
        else:
            unans_rows.append((title, q, ctx))

    rng.shuffle(ans_rows)
    rng.shuffle(unans_rows)

    records: List[Dict] = []

    # 1. Span (50% answerable, 50% real unanswerable hard negatives)
    half = n_span // 2
    for _, q, ctx, c0, c1, a_text in ans_rows[:half]:
        records.append(
            {
                "task": "span",
                "query": q,
                "context": ctx,
                "is_answerable": 1,
                "char_start": c0,
                "char_end": c1,
                "answer": a_text,
            }
        )
    for _, q, ctx in unans_rows[:half]:
        records.append(
            {
                "task": "span",
                "query": q,
                "context": ctx,
                "is_answerable": 0,
                "char_start": 0,
                "char_end": 0,
                "answer": "",
            }
        )

    # 2. Rerank (50% positive, 50% hard negative from same Wikipedia article or unanswerable)
    rr_half = n_rerank // 2
    for title, q, ctx, _, _, _ in ans_rows[:rr_half]:
        records.append({"task": "rerank", "query": q, "text": ctx, "label": 1})
        # Pick a different paragraph from the SAME Wikipedia article as a hard negative
        cands = [c for c in by_title[title] if c != ctx]
        if cands:
            records.append({"task": "rerank", "query": q, "text": rng.choice(cands), "label": 0})
    for _, q, ctx in unans_rows[: max(0, rr_half - len(ans_rows[:rr_half]))]:
        records.append({"task": "rerank", "query": q, "text": ctx, "label": 0})

    return records


def _build_snli_records(split_ds, n_nli: int, rng: random.Random) -> List[Dict]:
    # SNLI labels: 0=entailment, 1=neutral, 2=contradiction (-1=no consensus)
    # Our DiscriminativeCore NLI labels: 0=entails, 1=contradicts, 2=insufficient
    label_map = {0: 0, 2: 1, 1: 2}
    buckets: Dict[int, List[Dict]] = {0: [], 1: [], 2: []}
    for row in split_ds:
        lbl = int(row["label"])
        if lbl not in label_map:
            continue
        mapped = label_map[lbl]
        buckets[mapped].append(
            {
                "task": "nli",
                "evidence": row["premise"],
                "claim": row["hypothesis"],
                "label": mapped,
            }
        )

    per_class = n_nli // 3
    out: List[Dict] = []
    for c in (0, 1, 2):
        rng.shuffle(buckets[c])
        out.extend(buckets[c][:per_class])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch open SQuAD v2 + SNLI datasets into unified JSONL.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/open_real_80k"))
    ap.add_argument("--train-per-task", type=int, default=20000)
    ap.add_argument("--val-per-task", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    print("Loading rajpurkar/squad_v2 (CC-BY-SA 4.0)...", flush=True)
    squad = load_dataset("rajpurkar/squad_v2")
    print("Loading stanfordnlp/snli (CC-BY-SA 4.0)...", flush=True)
    snli = load_dataset("stanfordnlp/snli")

    train_records: List[Dict] = []
    train_records.extend(_build_squad_records(squad["train"], args.train_per_task, args.train_per_task, rng))
    train_records.extend(_build_snli_records(snli["train"], args.train_per_task, rng))
    train_tool = [r for r in generate_multitask_records(args.train_per_task, seed=args.seed) if r["task"] == "tool"]
    train_records.extend(train_tool[: args.train_per_task])
    rng.shuffle(train_records)

    val_records: List[Dict] = []
    val_records.extend(_build_squad_records(squad["validation"], args.val_per_task, args.val_per_task, rng))
    val_records.extend(_build_snli_records(snli["validation"], args.val_per_task, rng))
    val_tool = [r for r in generate_multitask_records(args.val_per_task, seed=args.seed + 1) if r["task"] == "tool"]
    val_records.extend(val_tool[: args.val_per_task])
    rng.shuffle(val_records)

    write_jsonl(train_records, args.out_dir / "train.jsonl")
    write_jsonl(val_records, args.out_dir / "val.jsonl")

    counts_tr = defaultdict(int)
    for r in train_records:
        counts_tr[r["task"]] += 1
    counts_va = defaultdict(int)
    for r in val_records:
        counts_va[r["task"]] += 1

    print(f"Wrote {len(train_records)} train {dict(counts_tr)} and {len(val_records)} val {dict(counts_va)} to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
