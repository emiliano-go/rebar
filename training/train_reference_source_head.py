#!/usr/bin/env python3
"""Train the top-level reference-source head on broad, domain-neutral data.

The generator varies parameter names (taken from open function schemas),
value kinds (files, cities, ids, dates, numbers, emails, products, symbols),
candidate counts/orders, source tags, many languages' ordinal/demonstrative
forms, explicit mentions, and missing references.  No BFCL episode request
or gold call is read.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.reference_source_head import (  # noqa: E402
    ReferenceModel, _dense, _pack, _text)
from training.open_tool_docs import OUT as OPEN_DOCS, refuse_benchmark  # noqa: E402

SOURCES = ["prior_result", "state", "current_span", "missing"]

ORDINALS = {
    "en": ["first", "second", "third", "fourth", "fifth", "last", "next", "previous"],
    "es": ["primero", "segundo", "tercero", "cuarto", "quinto", "último", "siguiente", "anterior"],
    "fr": ["premier", "deuxième", "troisième", "quatrième", "cinquième", "dernier", "suivant", "précédent"],
    "de": ["erste", "zweite", "dritte", "vierte", "fünfte", "letzte", "nächste", "vorherige"],
    "pt": ["primeiro", "segundo", "terceiro", "quarto", "quinto", "último", "próximo", "anterior"],
    "it": ["primo", "secondo", "terzo", "quarto", "quinto", "ultimo", "prossimo", "precedente"],
    "ja": ["最初", "2番目", "3番目", "4番目", "5番目", "最後", "次", "前"],
    "zh": ["第一个", "第二个", "第三个", "第四个", "第五个", "最后一个", "下一个", "前一个"],
}

POOLS = {
    "file": ["config.py", "real_config.py", "notes.txt", "report.pdf", "data.csv",
             "settings.json", "summary.md", "archive.log"],
    "city": ["Paris", "Madrid", "Montevideo", "London", "Tokyo", "Berlin",
             "Lisbon", "Rome"],
    "id": ["ID-104", "ID-208", "ID-311", "ID-422", "ID-537", "ID-640"],
    "number": ["12", "30", "48", "75", "100", "250", "480"],
    "date": ["Monday", "next Friday", "2026-12-25", "tomorrow", "May 3"],
    "email": ["ana@example.com", "ben@example.org", "carla@example.net"],
    "symbol": ["AAPL", "MSFT", "TSLA", "NVDA", "AMZN"],
    "product": ["blue widget", "studio lamp", "travel card", "pro plan"],
    "user": ["alice", "bob", "carla", "dan"],
    "generic": ["alpha", "beta", "gamma", "delta", "omega", "sigma"],
}

DEMONSTRATIVES = ["that", "this", "the same", "the current", "the previous",
                  "the one from before", "the one we just discussed", "it",
                  "ese", "esa", "cet", "diese", "esse", "questo", "それ", "那个"]
ORDINAL_KEYS = ["first", "second", "third", "fourth", "fifth", "last", "next", "previous"]


def _pool_for(param: str):
    p = re.sub(r"[^a-z0-9]+", "_", str(param).lower())
    if any(w in p for w in ("file", "path", "document", "source", "destination", "folder")):
        return POOLS["file"]
    if any(w in p for w in ("city", "place", "location", "airport", "origin", "departure")):
        return POOLS["city"]
    if any(w in p for w in ("email", "mail")):
        return POOLS["email"]
    if any(w in p for w in ("symbol", "ticker", "stock")):
        return POOLS["symbol"]
    if any(w in p for w in ("user", "name", "recipient", "receiver")):
        return POOLS["user"]
    if any(w in p for w in ("date", "day", "time", "checkin", "check_in")):
        return POOLS["date"]
    if any(w in p for w in ("id", "number", "amount", "price", "count", "limit")):
        return POOLS["number"]
    if any(w in p for w in ("product", "item", "title")):
        return POOLS["product"]
    return POOLS["generic"]


def _param_names(doc_dir, open_paths):
    from training.eval_guard import refuse_benchmark

    doc_dir = refuse_benchmark(doc_dir)
    out = set()
    for path in glob.glob(os.path.join(doc_dir, "*.json")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                fn = json.loads(line)
                out.update((fn.get("parameters") or {}).get("properties") or {})
    for path in open_paths:
        path = refuse_benchmark(path)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                for fn in row.get("functions") or row.get("tools") or []:
                    if isinstance(fn, dict):
                        out.update((fn.get("parameters") or {}).get("properties") or {})
                if len(out) > 300:
                    break
    return sorted(out)


def _sample_candidates(rng, pool, count, sources):
    vals = rng.sample(pool, min(count, len(pool)))
    while len(vals) < count:
        vals.append(rng.choice(pool) + " " + str(rng.randint(1, 99)))
    return [{"value": v, "source": s} for v, s in zip(vals, sources)]


def make_rows(rng, params, n):
    rows = []
    ordinal_forms = [(lang, word, key) for lang, words in ORDINALS.items()
                     for word, key in zip(words, ORDINAL_KEYS)]
    for _ in range(n):
        param = rng.choice(params)
        pool = _pool_for(param)
        count = rng.randint(2, 5)
        kind = rng.choices(["ordinal", "state", "explicit", "missing"],
                           weights=[0.55, 0.18, 0.14, 0.13], k=1)[0]
        if kind == "ordinal":
            lang, word, key = rng.choice(ordinal_forms)
            idx = {"first": 0, "second": 1, "third": 2, "fourth": 3,
                   "fifth": 4, "last": count - 1, "next": count - 1,
                   "previous": max(0, count - 2)}[key]
            idx = min(idx, count - 1)
            src = rng.choice(["prior_result", "state"])
            cands = _sample_candidates(rng, pool, count, [src] * count)
            # Shuffle only the distractors' order, keeping the ordinal mapping
            # to the final candidate order; gold is idx in the final list.
            if lang in ("es", "fr", "de", "pt", "it"):
                clause = rng.choice([
                    f"use the {word} {param}",
                    f"dame el {word} {param}",
                    f"prends le {word} {param}",
                    f"nimm die {word} {param}",
                ])
            elif lang in ("ja", "zh"):
                clause = f"{word} {param}"
            else:
                clause = rng.choice([
                    f"the {word} {param}", f"use the {word} {param}",
                    f"pick the {word} {param} from the result list",
                    f"the {word} one for {param}",
                    f"display the {word} {param} found",
                    f"use the {word} {param} from the result",
                    f"the {word} item, please",
                    f"display the last line of the {word} {param}",
                    f"read the first line of the {word} {param}",
                    f"move the {word} {param} to the second folder",
                ])
            gold = idx
        elif kind == "state":
            sources = [rng.choice(["state", "prior_result"]) for _ in range(count)]
            cands = _sample_candidates(rng, pool, count, sources)
            state_idxs = [i for i, c in enumerate(cands) if c["source"] == "state"]
            gold = rng.choice(state_idxs or [0])
            if not state_idxs:
                cands[gold]["source"] = "state"
            clause = rng.choice([
                f"use {DEMONSTRATIVES[0]} {param}",
                f"what about {DEMONSTRATIVES[1]} {param}",
                f"choose {DEMONSTRATIVES[2]} {param}",
                f"the {param} from before",
                f"please use {rng.choice(DEMONSTRATIVES)} {param}",
            ])
        elif kind == "explicit":
            val = rng.choice(pool)
            cands = _sample_candidates(rng, pool, count,
                                       [rng.choice(["prior_result", "state"])] * count)
            cands[0] = {"value": val, "source": "current_span"}
            rng.shuffle(cands)
            gold = next(i for i, c in enumerate(cands) if c["source"] == "current_span")
            clause = rng.choice([
                f"use {val} for {param}", f"set {param} to {val}",
                f"the {param} is {val}", f"please handle {param} {val}",
            ])
        else:
            cands = _sample_candidates(rng, pool, count,
                                       [rng.choice(["prior_result", "state"])] * count)
            clause = rng.choice([
                "what is the weather", "please continue", "sounds good",
                "thanks, that's all", "what else do you need",
            ])
            gold = count  # missing candidate appended below
        # The inference module always appends a missing candidate.
        cands.append({"value": "", "source": "missing"})
        rows.append((clause, param, cands, gold))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=OPEN_DOCS, type=refuse_benchmark)
    ap.add_argument("--open", action="append", default=[
        "/data/agent-work/tmp/glaive_fc_12k.jsonl",
        "/data/agent-work/tmp/hermes_fc_10k.jsonl"])
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--out", default=str(ROOT / "models" / "reference_source_head" / "reference_source_head.pt"))
    ap.add_argument("--report", default="/data/agent-work/tmp/reference_source_head_report.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    params = _param_names(args.docs, args.open)
    rows = make_rows(rng, params, args.n)
    rng.shuffle(rows)
    split = int(len(rows) * 0.88)
    train_rows, dev_rows = rows[:split], rows[split:]
    model = ReferenceModel(4096, args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-4)
    lossfn = torch.nn.CrossEntropyLoss()

    def batch_tensors(batch):
        texts, dense, spans = [], [], []
        for clause, param, cands, gold in batch:
            start = len(texts)
            texts.extend([_text(clause, param, c, i)
                          for i, c in enumerate(cands)])
            dense.extend([_dense(clause, param, c, i, len(cands))
                          for i, c in enumerate(cands)])
            spans.append((start, len(texts), gold))
        x, off, d = _pack(texts, dense)
        return x.to(device), off.to(device), d.to(device), spans

    def loss_for(spans, scores):
        losses = []
        for start, end, gold in spans:
            idx = min(gold, end - start - 1)
            logits = scores[start:end]
            losses.append(lossfn(logits.unsqueeze(0),
                                 torch.tensor([idx], device=device)))
        return torch.stack(losses).mean()

    for ep in range(args.epochs):
        rng.shuffle(train_rows)
        total = 0.0; nb = 0
        for start in range(0, len(train_rows), 128):
            batch = train_rows[start:start + 128]
            x, off, d, spans = batch_tensors(batch)
            scores = model(x, off, d)
            loss = loss_for(spans, scores)
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss.detach()); nb += 1
        print("epoch", ep + 1, "loss", round(total / max(1, nb), 4), flush=True)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for start in range(0, len(dev_rows), 128):
            batch = dev_rows[start:start + 128]
            x, off, d, spans = batch_tensors(batch)
            scores = model(x, off, d)
            for s0, e0, gold in spans:
                logits = scores[s0:e0]
                pred = logits.argmax(-1).item()
                correct += int(pred == gold); total += 1
    report = {"n": args.n, "train_n": len(train_rows), "dev_n": len(dev_rows),
              "dev_accuracy": correct / max(1, total),
              "params": len(params), "ordinal_languages": len(ORDINALS),
              "sources": SOURCES, "no_benchmark_episode_queries_or_gold": True}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dim": 4096,
                "hidden": args.hidden, "report": report}, args.out)
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    print("device", device)


if __name__ == "__main__":
    main()
