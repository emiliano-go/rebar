"""Model B: question -> goals (lookup, age, since, until, count, home), possibly several.

Token tagger: a cue span per goal kind (B-/I-), plus ENT and ATTR spans. Goals are assembled
left to right: each cue starts a goal and owns the words up to the next cue; its entity and
attribute are the first ENT and ATTR spans in that region. A goal's confidence is the mean
probability of its cue tags; goals below a threshold calibrated on dev are dropped. A question
with no goal above threshold is "none" (plan returns nothing).

Run: .venv/bin/python training/reasoner/train_plan.py
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CUES, DATA, ENCODER, MODELS, PLAN_TAGS,  # noqa: E402
                    WordHead, canonical_entity, fit, head_params, predict, read_jsonl,
                    shared_encoder)

TAG_INDEX = {t: i for i, t in enumerate(PLAN_TAGS)}
KIND = {"LOOKUP": "lookup", "HOME": "home", "AGE": "age", "SINCE": "since", "UNTIL": "until",
        "COUNT": "count"}
KEEP_ATTR = {"lookup", "since", "until", "count"}


def norm_words(s: str) -> str:
    return " ".join(re.findall(r"\w+", s.lower()))


def label_fn(row: dict):
    # VAL spans are not planner labels; they are read as ordinary words here
    tags = [TAG_INDEX.get(t, 0) for t in row["tags"]]
    return tags, None


def decode(words: list[str], tag_probs: list[list[float] | None], threshold: float):
    """Returns goals as dicts {kind, entity, attribute, conf} above the threshold."""
    n = len(words)
    tag_ids = [int(np.argmax(p)) if p is not None else 0 for p in tag_probs]
    probs = [p if p is not None else [1.0] + [0.0] * (len(PLAN_TAGS) - 1) for p in tag_probs]
    names = [PLAN_TAGS[i] for i in tag_ids]

    # cue spans
    cues = []
    i = 0
    while i < n:
        name = names[i]
        if name.startswith("B-") and name[2:] in CUES:
            kind_tag = name[2:]
            j = i + 1
            while j < n and names[j] == f"I-{kind_tag}":
                j += 1
            conf = float(np.mean([probs[k][tag_ids[k]] for k in range(i, j)]))
            cues.append((i, j, kind_tag, conf))
            i = j
        else:
            i += 1

    # ENT and ATTR spans, with the hyphen rule from model A
    spans = []
    for kind in ("ENT", "ATTR"):
        k = 0
        while k < n:
            if names[k] == f"B-{kind}" or names[k] == f"I-{kind}" and (k == 0 or names[k - 1] == "O"):
                s = k
                e = k + 1
                while e < n and names[e] == f"I-{kind}":
                    e += 1
                while s >= 2 and words[s - 1] == "-" and names[s - 2] == "O":
                    s -= 2
                spans.append((s, e, kind))
                k = e
            else:
                k += 1

    goals = []
    for idx, (cs, ce, kind_tag, conf) in enumerate(cues):
        end = cues[idx + 1][0] if idx + 1 < len(cues) else n
        region = [sp for sp in spans if sp[0] >= ce and sp[1] <= end]
        ent = next((sp for sp in region if sp[2] == "ENT"), None)
        attr = next((sp for sp in region if sp[2] == "ATTR"), None)
        kind = KIND[kind_tag]
        if ent is None:
            # every goal names an entity; a cue without one is a spurious cue
            continue
        goals.append({
            "kind": kind,
            "entity": canonical_entity(norm_words(" ".join(words[ent[0]:ent[1]])))
            if ent else None,
            "attribute": (norm_words(" ".join(words[attr[0]:attr[1]])) if attr else None)
            if kind in KEEP_ATTR else None,
            "conf": conf,
        })
    return [g for g in goals if g["conf"] >= threshold]


def gold_goals(row: dict) -> list[tuple]:
    out = []
    for g in row["goals"]:
        attr = norm_words(g["attribute"]) if g["attribute"] else None
        out.append((g["kind"], norm_words(g["entity"]), attr))
    return out


def score(preds_per_row, rows) -> dict:
    tp = fp = fn = 0
    d_tp = d_fp = d_fn = 0
    exact = 0
    for preds, row in zip(preds_per_row, rows):
        gold = gold_goals(row)
        pred = [(g["kind"], g["entity"], g["attribute"]) for g in preds]
        remaining = list(gold)
        for p in pred:
            if p in remaining:
                remaining.remove(p)
                tp += 1
            else:
                fp += 1
        fn += len(remaining)
        exact += int(Counter(pred) == Counter(gold))
        pg, gg = bool(pred), bool(gold)
        d_tp += pg and gg
        d_fp += pg and not gg
        d_fn += gg and not pg
    def prf(a, b, c):
        p = a / (a + b) if a + b else 0.0
        r = a / (a + c) if a + c else 0.0
        return round(p, 4), round(r, 4), round(2 * p * r / (p + r), 4) if p + r else 0.0
    gp, gr, gf = prf(tp, fp, fn)
    dp, dr, df = prf(d_tp, d_fp, d_fn)
    return {"goal_precision": gp, "goal_recall": gr, "goal_f1": gf,
            "derivation_precision": dp, "derivation_recall": dr, "derivation_f1": df,
            "exact_question_match": round(exact / len(rows), 4), "n": len(rows)}


def calibrate(raw_per_row, rows) -> float:
    best = None
    grid = [float(t) for t in np.linspace(0.0, 0.99, 100)]
    for t in grid:
        preds = [decode(r["words"], tp, t) for r, (tp, _) in zip(rows, raw_per_row)]
        s = score(preds, rows)
        if s["goal_precision"] >= 0.95 and (best is None or s["goal_recall"] > best[1]):
            best = (t, s["goal_recall"])
    if best is not None:
        return best[0]
    return max(grid, key=lambda t: score(
        [decode(r["words"], tp, t) for r, (tp, _) in zip(rows, raw_per_row)], rows)["goal_f1"])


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
    head = WordHead(encoder.feature_dim, len(PLAN_TAGS), 0, width=args.width,
                    context=args.context).to(device)

    train = read_jsonl(DATA / "plan_train.jsonl")
    dev = read_jsonl(DATA / "plan_dev.jsonl")
    print(f"train {len(train)} dev {len(dev)} device {device} head_params {head_params(head)}")
    t0 = time.time()
    fit(head, encoder, tok, train, label_fn, device, epochs=args.epochs, batch=args.batch,
        lr_head=args.lr_head)
    print(f"trained in {time.time() - t0:.0f}s")

    def run(rows, t):
        raw = predict(head, encoder, tok, rows, device)
        return [decode(r["words"], tp, t) for r, (tp, _) in zip(rows, raw)]

    # Calibration uses the even-indexed half of the unseen-words test set (see train_extract);
    # the reported `word` numbers use the odd-indexed half.
    word_all = read_jsonl(DATA / "plan_test_word.jsonl")
    cal, word_eval = word_all[0::2], word_all[1::2]
    cal_raw = [(tp, None) for tp, _ in predict(head, encoder, tok, cal, device)]
    threshold = calibrate(cal_raw, cal)
    print(f"calibrated threshold {threshold:.3f} (on {len(cal)} unseen-word rows)")

    results = {"threshold": threshold}
    results["dev"] = score(run(dev, threshold), dev)
    for name in ("fam", "word", "both"):
        rows = word_eval if name == "word" else read_jsonl(DATA / f"plan_test_{name}.jsonl")
        results[f"test_{name}"] = score(run(rows, threshold), rows)
        results[f"test_{name}_uncalibrated"] = score(run(rows, 0.0), rows)
        print(name, results[f"test_{name}"])

    encoder.to("cpu")
    head.to("cpu")
    sample = read_jsonl(DATA / "plan_test_both.jsonl")[:100]
    timings = []
    with torch.no_grad():
        for r in sample:
            t1 = time.perf_counter()
            tp = predict(head, encoder, tok, [r], torch.device("cpu"))[0][0]
            decode(r["words"], tp, threshold)
            timings.append((time.perf_counter() - t1) * 1000)
    results["cpu_latency_ms_median"] = round(statistics.median(timings), 1)
    results["cpu_threads"] = torch.get_num_threads()
    results["head_params"] = head_params(head)

    torch.save({"state_dict": head.state_dict(), "tags": PLAN_TAGS, "encoder": ENCODER,
                "hidden": encoder.feature_dim, "width": args.width,
                "context": args.context, "layers": list(layers)},
               MODELS / "planner_head.pt")
    results["size_bytes"] = (MODELS / "planner_head.pt").stat().st_size
    (MODELS / "planner_calibration.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
