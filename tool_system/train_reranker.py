#!/usr/bin/env python3
"""Train the catalogue reranker (roadmap Phase 0 item: learned reranker).

Dataset: MCP-Atlas public tasks (name-only specs, exactly as
agent_bench's mcp_atlas subset builds them). Candidates come from
mcp_client.discover() with the reranker disabled, so labels reflect
lexical ranking; the positive is the gold trajectory's first tool.
Features are mcp_client._rerank_features (shared with serving).

Model: L2-regularized logistic regression (numpy gradient descent,
deterministic, no sklearn dependency). Split is by task-id hash
(20% holdout), so the gate measures generalization to unseen tasks.

The weights file is written with enabled=true only when holdout
pick@1 strictly beats lexical pick@1; otherwise enabled=false and
serving stays lexical (the evaluation result is recorded either
way, in the weights file's metrics and on stdout).

Run: python3 train_reranker.py [--limit 500] [--out reranker_weights.json]
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_RERANKER"] = "0"  # dataset must reflect lexical ranking

import agent_bench as ab  # noqa: E402
import mcp_client as mc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FEATURE_NAMES = ["score_ratio", "log1p_score", "name_hits", "hits",
                 "name_len", "desc_len", "params_len", "required_count",
                 "is_read", "is_write_schema"]


def build_dataset(limit):
    path = os.environ.get("MCP_ATLAS_DATA", ab.MCP_ATLAS_DEFAULT)
    df = pd.read_parquet(path)
    if limit:
        df = df.head(limit)
    X, y, meta = [], [], []  # meta: (task, candidate_name, is_gold)
    n_tasks = n_covered = 0
    for _, row in df.iterrows():
        golds = ab._gold_tools(row["TRAJECTORY"])
        if not golds:
            continue
        n_tasks += 1
        tools = [ab._tool(n, "", {}, [])
                 for n in ab._enabled_tools(row["ENABLED_TOOLS"])]
        ranked, _ = mc.discover(str(row["PROMPT"]), tools, max_k=10)
        if not ranked:
            continue
        top = ranked[0][0]
        gold = golds[0]
        covered = any(r[2] == gold for r in ranked)
        n_covered += 1 if covered else 0
        if not covered:
            continue
        for r in ranked:
            ent = mc._CATALOGUE.entries.get(r[2], (None, None))[1]
            X.append(mc._rerank_features(r, ent, top))
            y.append(1 if r[2] == gold else 0)
            meta.append((str(row["TASK"]), r[2]))
    return (np.array(X, dtype=np.float64), np.array(y, dtype=np.float64),
            meta, n_tasks, n_covered)


def _is_holdout(task):
    return int(hashlib.sha1(task.encode("utf-8")).hexdigest()[:2], 16) % 5 == 0


def _pick_at_1(X, y, meta, probs=None):
    """Per-task pick@1 over candidate groups, in meta order."""
    groups = {}
    order = []
    for i, (task, _name) in enumerate(meta):
        if task not in groups:
            groups[task] = []
            order.append(task)
        groups[task].append(i)
    lex_ok = model_ok = 0
    for task in order:
        idxs = groups[task]
        gold_i = next(i for i in idxs if y[i] == 1)
        if idxs[0] == gold_i:
            lex_ok += 1
        if probs is not None and max(idxs, key=lambda i: probs[i]) == gold_i:
            model_ok += 1
    return lex_ok, model_ok, len(order)


def train(Xtr, ytr, epochs=500, lr=0.5, l2=1e-3):
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0)
    std[std == 0] = 1.0
    Xs = (Xtr - mean) / std
    w = np.zeros(Xs.shape[1])
    b = 0.0
    n = len(Xs)
    for _ in range(epochs):
        z = Xs @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = Xs.T @ (p - ytr) / n + l2 * w
        grad_b = float((p - ytr).mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b, mean, std


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(HERE,
                                                  "reranker_weights.json"))
    args = ap.parse_args(argv)
    X, y, meta, n_tasks, n_covered = build_dataset(args.limit)
    print("tasks=%d covered=%d candidates=%d positives=%d"
          % (n_tasks, n_covered, len(X), int(y.sum())))
    tr_idx = [i for i, (t, _n) in enumerate(meta) if not _is_holdout(t)]
    ho_idx = [i for i, (t, _n) in enumerate(meta) if _is_holdout(t)]
    w, b, mean, std = train(X[tr_idx], y[tr_idx], epochs=args.epochs)

    def probs(idxs):
        Xs = (X[idxs] - mean) / std
        return 1.0 / (1.0 + np.exp(-(Xs @ w + b)))

    ho_meta = [meta[i] for i in ho_idx]
    lex_ho, model_ho, n_ho = _pick_at_1(X[ho_idx], y[ho_idx], ho_meta,
                                        probs(ho_idx))
    tr_meta = [meta[i] for i in tr_idx]
    lex_tr, model_tr, n_tr = _pick_at_1(X[tr_idx], y[tr_idx], tr_meta,
                                        probs(tr_idx))
    print("train pick@1 lexical=%d/%d model=%d/%d"
          % (lex_tr, n_tr, model_tr, n_tr))
    print("holdout pick@1 lexical=%d/%d model=%d/%d"
          % (lex_ho, n_ho, model_ho, n_ho))
    enabled = model_ho > lex_ho
    weights = {
        "enabled": bool(enabled),
        "features": FEATURE_NAMES,
        "coef": [float(c) for c in w],
        "intercept": float(b),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "trained_on": "mcp-atlas public split, name-only specs",
        "metrics": {"n_tasks": n_tasks, "covered": n_covered,
                    "holdout": {"lexical": lex_ho, "model": model_ho,
                                "n": n_ho},
                    "train": {"lexical": lex_tr, "model": model_tr,
                              "n": n_tr}},
    }
    with open(args.out, "w") as fh:
        json.dump(weights, fh, indent=1)
    print("enabled=%s wrote %s" % (enabled, args.out))
    print("TRAIN-RERANKER-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
