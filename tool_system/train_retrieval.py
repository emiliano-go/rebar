#!/usr/bin/env python3
"""Supervised retrieval expansion training (roadmap Phase 7).

Learns token-level soft synonyms from MCP-Atlas gold trajectories:
PPMI over (prompt token, gold-tool token) co-occurrence, factorized
by SVD into prompt/tool token embeddings; each prompt token's
expansions are its nearest tool tokens. Purely derived from the
training pairs - no hand-written word lists.

Gate: held-out tasks (hash split) must improve pick@1 over plain
discover(); expansions.json ships enabled=false otherwise, with
full metrics recorded either way.

Run: python3 train_retrieval.py [--limit 500] [--out expansions.json]
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_RERANKER"] = "0"

import agent_bench as ab  # noqa: E402
import mcp_client as mc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DIM = 64
TOPK = 5
COS_MIN = 0.35


def _is_holdout(task):
    return int(hashlib.sha1(task.encode("utf-8")).hexdigest()[:2], 16) % 5 == 0


def _tool_tokens(name):
    return mc._stem_tokens(name)


def load_tasks(limit):
    path = os.environ.get("MCP_ATLAS_DATA", ab.MCP_ATLAS_DEFAULT)
    df = pd.read_parquet(path)
    if limit:
        df = df.head(limit)
    tasks = []
    for _, row in df.iterrows():
        golds = ab._gold_tools(row["TRAJECTORY"])
        if not golds:
            continue
        tasks.append({
            "id": str(row["TASK"]),
            "prompt": str(row["PROMPT"]),
            "enabled": ab._enabled_tools(row["ENABLED_TOOLS"]),
            "gold_first": golds[0],
            "gold_tools": golds,
        })
    return tasks


def build_matrix(tasks):
    pair_counts = Counter()
    ptok_tasks = Counter()
    ttok_tasks = Counter()
    for t in tasks:
        ptoks = set(mc._stem_tokens(t["prompt"]))
        ttoks = set()
        for g in t["gold_tools"]:
            ttoks |= set(_tool_tokens(g))
        for p in ptoks:
            for q in ttoks:
                pair_counts[(p, q)] += 1
        for p in ptoks:
            ptok_tasks[p] += 1
        for q in ttoks:
            ttok_tasks[q] += 1
    # Keep tokens with at least two supporting tasks (noise control).
    p_vocab = sorted(t for t, c in ptok_tasks.items() if c >= 2)
    t_vocab = sorted(t for t, c in ttok_tasks.items() if c >= 2)
    p_index = {t: i for i, t in enumerate(p_vocab)}
    t_index = {t: i for i, t in enumerate(t_vocab)}
    total = sum(pair_counts[k] for k in pair_counts
                if k[0] in p_index and k[1] in t_index)
    M = np.zeros((len(p_vocab), len(t_vocab)), dtype=np.float64)
    for (p, q), c in pair_counts.items():
        if p in p_index and q in t_index:
            M[p_index[p], t_index[q]] = c
    if total == 0 or M.size == 0:
        return {}, p_vocab, t_vocab
    px = M.sum(axis=1, keepdims=True) / total
    py = M.sum(axis=0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((M / total) / (px @ py))
    ppmi = np.maximum(np.where(np.isfinite(pmi), pmi, 0.0), 0.0)
    return ppmi, p_vocab, t_vocab


def derive_expansions(ppmi, p_vocab, t_vocab):
    if ppmi.size == 0:
        return {}
    u, s, vt = np.linalg.svd(ppmi, full_matrices=False)
    k = int(min(DIM, min(ppmi.shape) - 1))
    if k < 2:
        return {}
    root_s = np.sqrt(s[:k])
    X = u[:, :k] * root_s          # prompt-token vectors
    Y = vt[:k].T * root_s          # tool-token vectors
    def _norm(M):
        n = np.linalg.norm(M, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return M / n
    Xn, Yn = _norm(X), _norm(Y)
    sims = Xn @ Yn.T
    expansions = {}
    for i, tok in enumerate(p_vocab):
        order = np.argsort(-sims[i])[:TOPK + 1]
        lst = []
        for j in order:
            syn = t_vocab[j]
            if syn != tok and sims[i, j] >= COS_MIN:
                lst.append(syn)
            if len(lst) >= TOPK:
                break
        if lst:
            expansions[tok] = lst
    return expansions


def _pick_at_1(tasks, expansions):
    """discover() top-1 == gold first tool, over the given tasks."""
    mc._EXPANSIONS = expansions
    mc._EXP_TRIED = True
    ok = 0
    for t in tasks:
        tools = [ab._tool(n, "", {}, []) for n in t["enabled"]]
        ranked, _ = mc.discover(t["prompt"], tools, max_k=10)
        if ranked and ranked[0][2] == t["gold_first"]:
            ok += 1
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(HERE, "expansions.json"))
    args = ap.parse_args(argv)
    tasks = load_tasks(args.limit)
    train_tasks = [t for t in tasks if not _is_holdout(t["id"])]
    hold_tasks = [t for t in tasks if _is_holdout(t["id"])]
    ppmi, p_vocab, t_vocab = build_matrix(train_tasks)
    expansions = derive_expansions(ppmi, p_vocab, t_vocab)
    print("tasks=%d train=%d holdout=%d expansions=%d tokens"
          % (len(tasks), len(train_tasks), len(hold_tasks),
             len(expansions)))
    mc._EXPANSIONS = None
    mc._EXP_TRIED = True
    base_ho = _pick_at_1(hold_tasks, None)
    exp_ho = _pick_at_1(hold_tasks, expansions)
    base_tr = _pick_at_1(train_tasks, None)
    exp_tr = _pick_at_1(train_tasks, expansions)
    print("holdout pick@1 lexical=%d/%d expanded=%d/%d"
          % (base_ho, len(hold_tasks), exp_ho, len(hold_tasks)))
    print("train   pick@1 lexical=%d/%d expanded=%d/%d"
          % (base_tr, len(train_tasks), exp_tr, len(train_tasks)))
    enabled = exp_ho > base_ho
    out = {
        "enabled": bool(enabled),
        "dim": DIM,
        "expansions": expansions,
        "trained_on": "mcp-atlas public split, gold trajectories (PPMI+SVD)",
        "metrics": {"n_tasks": len(tasks),
                    "holdout": {"lexical": base_ho, "expanded": exp_ho,
                                "n": len(hold_tasks)},
                    "train": {"lexical": base_tr, "expanded": exp_tr,
                              "n": len(train_tasks)}},
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("enabled=%s wrote %s" % (enabled, args.out))
    print("TRAIN-RETRIEVAL-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
