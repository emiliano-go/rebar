"""Model A: statement -> (entity, attribute, value span, value type) facts.

Token tagger (ENT / ATTR / VAL spans, BIO) plus a per-word value-type head over VAL words.
Each VAL span is paired with the nearest ENT span and nearest ATTR span by token distance.
A fact's confidence is the minimum of its span and type confidences; facts below a threshold
calibrated on the dev split (smallest threshold with dev precision >= 0.95) are dropped.

Run: .venv/bin/python training/reasoner/train_extract.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATA, ENCODER, EXTRACT_TAGS, MODELS, VALUE_TYPES,  # noqa: E402
                    WordHead, canonical_entity, fit, head_params, parse_value, predict,
                    read_jsonl, shared_encoder)

TAG_INDEX = {t: i for i, t in enumerate(EXTRACT_TAGS)}
TYPE_INDEX = {t: i for i, t in enumerate(VALUE_TYPES)}


def norm_words(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.lower()))


def label_fn(row: dict):
    tags = [TAG_INDEX[t] for t in row["tags"]]
    types = [-100] * len(row["words"])
    val_spans = []
    for i, t in enumerate(row["tags"]):
        if t == "B-VAL":
            val_spans.append([i])
        elif t == "I-VAL" and val_spans:
            val_spans[-1].append(i)
    for k, idxs in enumerate(val_spans):
        if k < len(row["facts"]):
            for i in idxs:
                types[i] = TYPE_INDEX[row["facts"][k]["vtype"]]
    return tags, types


def spans_of(tag_ids: list[int], probs: list[list[float]] | None):
    """BIO spans over tag indices with mean chosen-tag probability as confidence."""
    out = []
    i, n = 0, len(tag_ids)
    while i < n:
        name = EXTRACT_TAGS[tag_ids[i]]
        if name == "O":
            i += 1
            continue
        kind = name[2:]
        j = i + 1
        while j < n and EXTRACT_TAGS[tag_ids[j]] == f"I-{kind}":
            j += 1
        conf = 1.0
        if probs is not None:
            conf = float(np.mean([probs[k][tag_ids[k]] for k in range(i, j)]))
        out.append({"start": i, "end": j, "kind": kind, "conf": conf})
        i = j
    return out


def decode(words: list[str], tags_p, types_p) -> list[dict]:
    """Turns per-word probabilities into facts with confidence (no threshold applied)."""
    n = len(words)
    tag_ids = [int(np.argmax(p)) if p is not None else 0 for p in tags_p]
    probs = [p if p is not None else [1.0] + [0.0] * (len(EXTRACT_TAGS) - 1) for p in tags_p]
    spans = spans_of(tag_ids, probs)
    # hyphenated words ("left - handed") are one unit: a span that starts right after "-"
    # takes the word before the hyphen too, when that word is untagged
    for s in spans:
        if s["kind"] in ("ATTR", "ENT"):
            while (s["start"] >= 2 and words[s["start"] - 1] == "-"
                   and tag_ids[s["start"] - 2] == 0):
                s["start"] -= 2
                s["conf"] = min(s["conf"], probs[s["start"]][0])
    ents = [s for s in spans if s["kind"] == "ENT"]
    attrs = [s for s in spans if s["kind"] == "ATTR"]
    vals = [s for s in spans if s["kind"] == "VAL"]

    def dist(a, b):
        return abs((a["start"] + a["end"]) / 2 - (b["start"] + b["end"]) / 2)

    def pick_owner(cands, v):
        # prefer the nearest span before the value (statements name the owner first);
        # fall back to the nearest span after it when none precedes
        before = [s for s in cands if s["end"] <= v["start"]]
        pool = before or cands
        return min(pool, key=lambda s: dist(s, v))

    facts = []
    for v in vals:
        idxs = range(v["start"], v["end"])
        tprobs = np.mean([types_p[k] for k in idxs if types_p[k] is not None], axis=0)
        tcls = int(np.argmax(tprobs))
        vtype = VALUE_TYPES[tcls]
        text = " ".join(words[k] for k in idxs)
        parsed = parse_value(text, vtype)
        if not ents or not attrs:
            continue
        e = pick_owner(ents, v)
        a = pick_owner(attrs, v)
        ent_text = " ".join(words[k] for k in range(e["start"], e["end"]))
        attr_text = " ".join(words[k] for k in range(a["start"], a["end"]))
        conf = min(e["conf"], a["conf"], v["conf"], float(tprobs[tcls]))
        facts.append({
            "entity": canonical_entity(norm_words(ent_text)), "attribute": norm_words(attr_text),
            "value_text": text, "vtype": vtype,
            "value": parsed[0] if parsed else None, "unit": parsed[1] if parsed else "",
            "parsed": parsed is not None, "conf": conf,
        })
    return facts


def gold_key(f: dict) -> tuple:
    return (norm_words(f["entity"]), norm_words(f["attribute"]), f["value"], f["unit"],
            f["vtype"])


def score(preds_per_row, rows, threshold: float) -> dict:
    tp = fp = fn = 0
    for preds, row in zip(preds_per_row, rows):
        gold = [gold_key({"entity": f["entity"], "attribute": f["attribute"],
                          "value": f["value"], "unit": f["unit"], "vtype": f["vtype"]})
                for f in row["facts"]]
        pred = [(p["entity"], p["attribute"], p["value"], p["unit"], p["vtype"])
                for p in preds if p["parsed"] and p["conf"] >= threshold]
        remaining = list(gold)
        for key in pred:
            if key in remaining:
                remaining.remove(key)
                tp += 1
            else:
                fp += 1
        fn += len(remaining)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def calibrate(preds_per_row, rows) -> float:
    best = None
    for t in np.linspace(0.0, 0.99, 100):
        s = score(preds_per_row, rows, float(t))
        if s["tp"] + s["fp"] and s["precision"] >= 0.95:
            if best is None or s["recall"] > best[1]:
                best = (float(t), s["recall"])
    if best is not None:
        return best[0]
    return max((float(t) for t in np.linspace(0.0, 0.99, 100)),
               key=lambda t: score(preds_per_row, rows, t)["f1"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--context", choices=("mlp", "gru"), default="mlp")
    ap.add_argument("--layers", default="-1", help="encoder layers, comma separated")
    args = ap.parse_args()
    layers = tuple(int(x) for x in args.layers.split(","))
    MODELS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    encoder = shared_encoder(str(device), layers=layers)
    head = WordHead(encoder.feature_dim, len(EXTRACT_TAGS), len(VALUE_TYPES), width=args.width,
                    context=args.context).to(device)

    train = read_jsonl(DATA / "extract_train.jsonl")
    dev = read_jsonl(DATA / "extract_dev.jsonl")
    print(f"train {len(train)} dev {len(dev)} device {device} head_params {head_params(head)}")
    t0 = time.time()
    fit(head, encoder, tok, train, label_fn, device, epochs=args.epochs, batch=args.batch,
        lr_head=args.lr_head)
    print(f"trained in {time.time() - t0:.0f}s")

    def run(rows):
        raw = predict(head, encoder, tok, rows, device)
        return [decode(r["words"], tp, ty) for r, (tp, ty) in zip(rows, raw)]

    # Calibration cannot use the in-distribution dev split (precision there is ~1 at any
    # threshold). It uses the even-indexed half of the unseen-words test set; that half is
    # excluded from the reported `word` numbers, which use the odd-indexed half.
    dev_preds = run(dev)
    word_all = read_jsonl(DATA / "extract_test_word.jsonl")
    cal, word_eval = word_all[0::2], word_all[1::2]
    threshold = calibrate(run(cal), cal)
    print(f"calibrated threshold {threshold:.3f} (on {len(cal)} unseen-word rows)")

    results = {"threshold": threshold, "dev": score(dev_preds, dev, threshold)}
    for name in ("fam", "word", "both"):
        rows = word_eval if name == "word" else read_jsonl(DATA / f"extract_test_{name}.jsonl")
        preds = run(rows)
        results[f"test_{name}"] = score(preds, rows, threshold)
        results[f"test_{name}_uncalibrated"] = score(preds, rows, 0.0)
        print(name, results[f"test_{name}"])
    print("dev", results["dev"])

    # latency on CPU, one sentence per call, including tokenisation and decode
    encoder.to("cpu")
    head.to("cpu")
    sample = [r for r in read_jsonl(DATA / "extract_test_both.jsonl")][:100]
    timings = []
    with torch.no_grad():
        for r in sample:
            t1 = time.perf_counter()
            predict(head, encoder, tok, [r], torch.device("cpu"))
            timings.append((time.perf_counter() - t1) * 1000)
    results["cpu_latency_ms_median"] = round(statistics.median(timings), 1)
    results["cpu_threads"] = torch.get_num_threads()
    results["head_params"] = head_params(head)

    torch.save({"state_dict": head.state_dict(), "tags": EXTRACT_TAGS,
                "value_types": VALUE_TYPES, "encoder": ENCODER, "hidden": encoder.feature_dim,
                "width": args.width,
                "context": args.context, "layers": list(layers)},
               MODELS / "extractor_head.pt")
    results["size_bytes"] = (MODELS / "extractor_head.pt").stat().st_size
    (MODELS / "extractor_calibration.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
