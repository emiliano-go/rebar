#!/usr/bin/env python3
"""Train the top-level method-choice head.

Data:
- open Glaive/Hermes function-calling rows (query -> function calls),
- tool schema *documents* only from the multi-turn function-doc files:
  queries are generated from the method's own description/parameter names,
  never from episode requests or gold calls.

The schema docs are tool metadata available at inference time; no benchmark
episode file is read.  The trainer uses a listwise softmax over one
catalogue per row.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.method_choice_head import FEATURE_NAMES, MethodChoiceHead  # noqa: E402
from training import rust_fit  # noqa: E402
from training.open_tool_docs import OUT as OPEN_DOCS, refuse_benchmark  # noqa: E402


def _calls(row: dict) -> set:
    out = set()
    for call in row.get("calls") or []:
        if isinstance(call, dict):
            name = call.get("name") or call.get("function") or call.get("tool")
            if name:
                out.add(str(name))
    target = row.get("target")
    if target:
        out.add(str(target))
    return out


def _functions(row: dict) -> List[dict]:
    funcs = row.get("functions") or row.get("tools") or []
    if isinstance(funcs, dict):
        funcs = [v[0] if isinstance(v, (tuple, list)) else v
                 for v in funcs.values()]
    out = []
    for fn in funcs:
        if isinstance(fn, (tuple, list)) and fn:
            fn = fn[0]
        if isinstance(fn, dict) and fn.get("name"):
            out.append(fn)
    return out


def _read_open(path: str, cap: int, seed: int) -> List[Tuple[str, Dict[str, Any], set]]:
    from training.eval_guard import refuse_benchmark

    path = refuse_benchmark(path)
    rows: List[Tuple[str, Dict[str, Any], set]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            query = str(row.get("query") or "").strip()
            funcs = _functions(row)
            gold = _calls(row)
            specs = {str(fn["name"]): fn for fn in funcs}
            if not query or len(specs) < 2 or not (gold & set(specs)):
                continue
            rows.append((query, specs, gold))
            if len(rows) >= cap:
                break
    return rows


def _schema_rows(doc_dir: str) -> List[Tuple[str, Dict[str, Any], set]]:
    from training.eval_guard import refuse_benchmark

    doc_dir = refuse_benchmark(doc_dir)
    rows = []
    for path in sorted(glob.glob(os.path.join(doc_dir, "*.json"))):
        funcs = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    funcs.append(json.loads(line))
        specs = {str(fn["name"]): fn for fn in funcs if fn.get("name")}
        if len(specs) < 2:
            continue
        for name, fn in specs.items():
            desc = str(fn.get("description") or "")
            if "Tool description:" in desc:
                desc = desc.split("Tool description:", 1)[1].strip()
            params = fn.get("parameters") or {}
            params = params.get("properties") or {}
            pnames = " ".join(params)
            queries = [
                desc,
                ("please " + desc).strip(),
                (desc + " " + pnames).strip(),
            ]
            for query in queries:
                if query and len(query.split()) >= 3:
                    rows.append((query, specs, {name}))
    return rows


def build(rows):
    out = []
    for query, specs, gold in rows:
        names = list(specs)
        X = np.asarray([__import__("organ.method_choice_head", fromlist=["features"]).features(query, specs[n])
                        for n in names], dtype=np.float64)
        y = np.asarray([1.0 if n in gold else 0.0 for n in names])
        if y.sum() == 0:
            continue
        out.append((X, y))
    return out


def standardize(train, dev):
    X = np.concatenate([r[0] for r in train]) if train else np.zeros((1, len(FEATURE_NAMES)))
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd < 1e-6] = 1.0
    out_train = [((x - mu) / sd, y) for x, y in train]
    out_dev = [((x - mu) / sd, y) for x, y in dev]
    return mu, sd, out_train, out_dev


def train(rows, epochs=80, lr=0.05, l2=1e-4, seed=0):
    """A softmax over each row's catalogue, on linear scores of the features."""
    k = max(x.shape[0] for x, _y in rows)
    X = np.zeros((len(rows), k, len(FEATURE_NAMES)), dtype=np.float32)
    mask = np.zeros((len(rows), k), dtype=np.float32)
    y = np.zeros((len(rows), k), dtype=np.float32)
    for i, (xi, yi) in enumerate(rows):
        X[i, :len(xi)] = xi
        mask[i, :len(xi)] = 1.0
        y[i, :len(xi)] = yi / max(1e-9, yi.sum())
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(len(rows)) for _ in range(epochs)]).astype(np.uint32)
    got = rust_fit.net({"x": X, "mask": mask, "y": y, "order": order,
                        "w": np.zeros(len(FEATURE_NAMES), np.float32), "b": np.zeros(1, np.float32)},
                       lr=lr, batch=64, decay=l2)
    return got["w"].astype(np.float64), float(got["b"][0])


def evaluate(rows):
    top1 = top6 = n = 0; mrr = 0.0
    for X, y in rows:
        order = np.argsort(-(X @ w + b), kind="stable")
        gold = set(np.nonzero(y)[0])
        pos = [i + 1 for i, idx in enumerate(order) if idx in gold]
        if not pos:
            continue
        n += 1
        mrr += 1.0 / min(pos)
        top1 += int(min(pos) == 1)
        top6 += int(gold <= set(order[:6]))
    n = max(1, n)
    return {"n": n, "top1": top1 / n, "top6": top6 / n, "mrr": mrr / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--open", action="append", default=[
        "/data/agent-work/tmp/glaive_fc_12k.jsonl",
        "/data/agent-work/tmp/hermes_fc_10k.jsonl"])
    ap.add_argument("--docs", default=OPEN_DOCS, type=refuse_benchmark)
    ap.add_argument("--cap", type=int, default=7000)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out", default=str(ROOT / "models" / "method_choice_head" / "method_choice_head.npz"))
    ap.add_argument("--report", default="/data/agent-work/tmp/method_choice_head_report.json")
    args = ap.parse_args()
    rows = []
    for path in args.open:
        rows.extend(_read_open(path, args.cap, 7))
    schema = _schema_rows(args.docs)
    # Hold out a small slice of each open source and schema rows for report.
    random.Random(7).shuffle(rows)
    train_rows = rows[: int(len(rows) * 0.9)]
    dev_rows = rows[int(len(rows) * 0.9):]
    train_rows += schema[: int(len(schema) * 0.8)]
    dev_rows += schema[int(len(schema) * 0.8):]
    data = build(train_rows); dev = build(dev_rows)
    mu, sd, data, dev = standardize(data, dev)
    global w, b
    w, b = train(data, epochs=args.epochs)
    report = {
        "train": evaluate(data), "dev": evaluate(dev),
        "features": list(FEATURE_NAMES),
        "open_rows": len(rows), "schema_rows": len(schema),
        "no_benchmark_episode_queries_or_gold": True,
        "sources": {"open": args.open, "schema_docs_only": args.docs},
    }
    model = MethodChoiceHead(w=w, b=b, mean=mu, std=sd)
    model.save(Path(args.out))
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
