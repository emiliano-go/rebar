"""Fine-tune the reasoner's shared e5 encoder with both word heads, then set their thresholds.

    python -m training.reasoner.train --data DIR [--out SCRATCH]

extractor: statement -> facts (tags and value types per word). planner: question -> goals (tags).
Batches of the two alternate, so the encoder sees both label sets and each head only its own.
Trained by train-rs; calibrated on the unseen-word split and scored through the serving path.
Without --out it replaces the served model.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.reader_heads import ReaderHeads  # noqa: E402
from model.reasoner_text import (EXTRACT_TAGS, PLAN_TAGS, VALUE_TYPES,  # noqa: E402
                                 decode_facts, decode_goals, norm_words)
from model.rust_encoder import MODELS  # noqa: E402
from training import rust_fit  # noqa: E402

LAYERS = (12, 8, 4)  # encoder outputs the heads read (1 is the first layer), in this order
WIDTH = 256
MAX_LEN = 128
FOLDER = MODELS / "reasoner"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def extract_labels(row: dict) -> tuple[list[int], list[int]]:
    tags = [EXTRACT_TAGS.index(t) for t in row["tags"]]
    types = [-1] * len(row["words"])
    values: list[list[int]] = []
    for i, t in enumerate(row["tags"]):
        if t == "B-VAL":
            values.append([i])
        elif t == "I-VAL" and values:
            values[-1].append(i)
    for k, words in enumerate(values[:len(row["facts"])]):
        for i in words:
            types[i] = VALUE_TYPES.index(row["facts"][k]["vtype"])
    return tags, types


def plan_labels(row: dict) -> tuple[list[int], None]:
    # value spans are not planner labels; they are read as ordinary words here
    return [PLAN_TAGS.index(t) if t in PLAN_TAGS else 0 for t in row["tags"]], None


def part(tokenizer, head: str, rows: list[dict], labels) -> dict:
    """One `words` part; words cut off by the length limit are not scored."""
    out = {"kind": "words", "head": head, "layers": list(LAYERS), "rows": [], "at": [], "tags": [], "types": []}
    for row in rows:
        enc = tokenizer.encode(row["words"] or ["."], is_pretokenized=True)
        first: dict[int, int] = {}
        for at, word in enumerate(enc.word_ids):
            if word is not None:
                first.setdefault(word, at)
        tags, types = labels(row)
        out["rows"].append({"i": enc.ids, "t": enc.type_ids})
        out["at"].append([first[w] for w in sorted(first)])
        out["tags"].append(tags[:len(first)])
        if types is not None:
            out["types"].append(types[:len(first)])
    return out


def new_heads(rng: np.random.Generator, width_in: int) -> dict:
    """Both heads, initialised as torch initialises these layers."""
    state: dict = {}
    for head, tags, types in (("extractor", len(EXTRACT_TAGS), len(VALUE_TYPES)), ("planner", len(PLAN_TAGS), 0)):
        state[head + ".body.0.weight"] = np.ones(width_in, np.float32)
        state[head + ".body.0.bias"] = np.zeros(width_in, np.float32)
        state.update(rust_fit.new_head(head + ".body.2", width_in, WIDTH, rng))
        half = WIDTH // 2
        bound = 1.0 / np.sqrt(half)
        for way in ("", "_reverse"):
            for name, shape in (("weight_ih", (3 * half, WIDTH)), ("weight_hh", (3 * half, half)),
                                ("bias_ih", (3 * half,)), ("bias_hh", (3 * half,))):
                state[f"{head}.gru.{name}_l0{way}"] = rng.uniform(-bound, bound, shape).astype(np.float32)
        state.update(rust_fit.new_head(head + ".tag", WIDTH, tags, rng))
        if types:
            state.update(rust_fit.new_head(head + ".typ", WIDTH, types, rng))
    return state


def fact_score(preds_per_row, rows, threshold: float) -> dict:
    def key(f):
        return (f["entity"], f["attribute"], f["value"], f["unit"], f["vtype"])

    tp = fp = fn = 0
    for preds, row in zip(preds_per_row, rows):
        remaining = [(norm_words(f["entity"]), norm_words(f["attribute"]), f["value"], f["unit"], f["vtype"])
                     for f in row["facts"]]
        for p in preds:
            if not (p["parsed"] and p["conf"] >= threshold):
                continue
            if key(p) in remaining:
                remaining.remove(key(p))
                tp += 1
            else:
                fp += 1
        fn += len(remaining)
    return _prf(tp, fp, fn)


def goal_score(preds_per_row, rows) -> dict:
    tp = fp = fn = 0
    for preds, row in zip(preds_per_row, rows):
        gold = Counter((g["kind"], norm_words(g["entity"]),
                        norm_words(g["attribute"]) if g["attribute"] else None) for g in row["goals"])
        got = Counter((g["kind"], g["entity"], g["attribute"]) for g in preds)
        hit = sum((gold & got).values())
        tp, fp, fn = tp + hit, fp + sum(got.values()) - hit, fn + sum(gold.values()) - hit
    return _prf(tp, fp, fn)


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "tp": tp, "fp": fp, "fn": fn}


def calibrate(score_at) -> float:
    """The threshold with the most recall at precision 0.95 or better, else the best F1."""
    scored = [(float(t), score_at(float(t))) for t in np.linspace(0.0, 0.99, 100)]
    good = [(t, s) for t, s in scored if s["tp"] + s["fp"] and s["precision"] >= 0.95]
    if good:
        return max(good, key=lambda x: x[1]["recall"])[0]
    return max(scored, key=lambda x: x[1]["f1"])[0]


def evaluate(folder: Path, data: Path) -> None:
    """Set both thresholds on the unseen-word calibration rows, never on test rows."""
    heads = ReaderHeads(folder)

    def run(head, rows):
        return [heads._read(head, r["words"]) for r in rows]

    cal_e, cal_p = read_jsonl(data / "extract_cal_word.jsonl"), read_jsonl(data / "plan_cal_word.jsonl")
    raw_e, raw_p = run(heads.extractor, cal_e), run(heads.planner, cal_p)
    facts = [decode_facts(r["words"], *x) for r, x in zip(cal_e, raw_e)]
    extract = calibrate(lambda t: fact_score(facts, cal_e, t))
    plan = calibrate(lambda t: goal_score([decode_goals(r["words"], tp, t) for r, (tp, _) in zip(cal_p, raw_p)], cal_p))
    meta = {"layers": list(LAYERS), "extract_threshold": extract, "plan_threshold": plan}
    (folder / "reasoner.json").write_text(json.dumps(meta))
    print(f"== thresholds extract={extract:.2f} plan={plan:.2f}", flush=True)
    for split in ("fam", "word", "both"):
        rows = read_jsonl(data / f"extract_test_{split}.jsonl")
        preds = [decode_facts(r["words"], *x) for r, x in zip(rows, run(heads.extractor, rows))]
        print(f"== result extract_{split} {json.dumps(fact_score(preds, rows, extract))}", flush=True)
        rows = read_jsonl(data / f"plan_test_{split}.jsonl")
        preds = [decode_goals(r["words"], tp, plan) for r, (tp, _) in zip(rows, run(heads.planner, rows))]
        print(f"== result plan_{split} {json.dumps(goal_score(preds, rows))}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="what gen_data.py wrote")
    ap.add_argument("--out", type=Path, help="scratch directory (default: replace the served model)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sets = {"extractor": (read_jsonl(args.data / "extract_train.jsonl"), extract_labels),
            "planner": (read_jsonl(args.data / "plan_train.jsonl"), plan_labels)}
    per_epoch = sum((len(rows) + args.batch - 1) // args.batch for rows, _ in sets.values())
    steps = args.epochs * per_epoch
    steps = min(steps, args.max_steps) if args.max_steps else steps
    print("== data " + " ".join(f"{k}={len(v[0])}" for k, v in sets.items()) + f" steps={steps}", flush=True)
    tokenizer = rust_fit.Tokens(MAX_LEN).tokenizer

    def batches():
        done = 0
        while True:
            chunks = {}
            for head, (rows, _) in sets.items():
                order = list(range(len(rows)))
                rng.shuffle(order)
                chunks[head] = [[rows[i] for i in order[k:k + args.batch]] for k in range(0, len(order), args.batch)]
            for k in range(max(len(c) for c in chunks.values())):
                for head, (_, labels) in sets.items():
                    if k < len(chunks[head]):
                        yield [part(tokenizer, head, chunks[head][k], labels)]
                        done += 1
                        if done == steps:
                            return

    state = rust_fit.base_weights()
    state.update(new_heads(np.random.default_rng(args.seed), state["encoder.embeddings.word_embeddings.weight"].shape[1]
                           * len(LAYERS)))
    state = rust_fit.fit(state, batches(), encoder_lr=5e-5, head_lr=3e-3, steps=steps, warm=0.06, clip=1.0)
    evaluate(rust_fit.publish(state, FOLDER, args.out), args.data)
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
