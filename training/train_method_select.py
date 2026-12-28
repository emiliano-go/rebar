#!/usr/bin/env python3
"""Train the supervised method selector on open schema-grounded rows.

Every row is ``{"query", "functions", "calls"}``: the catalogue the request
offers and the function(s) it actually calls.  For each row the organ's
feature matrix is built once (CQ head cosine, lexical shortlist, BM25, name /
description / parameter overlap, phrase and required coverage), then a
listwise softmax model learns which candidate the request means.

Evaluation is leave-one-source-out: every source file is scored by a model
that never saw it.  Savant is quarantined because its schemas copy BFCL; build
clean rows with ``training/rebuild_open_schema_rows.py``.  Loader code refuses
benchmark/Savant paths and skips BFCL schema/name matches.

Usage::

    REBAR_CQ_MODEL=... REBAR_CQ_TOKENIZER=... \\
    python training/train_method_select.py \\
        --source /data/agent-work/open_schema_rows/open_schema_rows.jsonl \\
        --out organ/method_select.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organ.method_select import (  # noqa: E402
    FEATURE_NAMES,
    MethodSelector,
)


#: Width of the feature vector without the optional prior columns.  The
#: on-disk cache stores only these, so adding or changing a prior never
#: invalidates an hour of CQ embeddings.
BASE_WIDTH = FEATURE_NAMES.index("prior")


def _prior_agent(catalogue):
    """The multi-turn hand matcher over one catalogue, environment-free."""
    import bfcl_mt_agent as MT

    class _Agent(MT.MultiTurnAgent):
        def __init__(self):
            self.catalogue = catalogue
            self.classes = []
            self.turn_text = ""
            self.facts = MT.Facts()
            self.state = MT.TurnState(turn=0, text="")
            self.last_ranked = []

    return _Agent()


def parent_prior(query, specs):
    """The hand matcher's top-6 scores for one catalogue, or {}."""
    try:
        tool_system = ROOT / "tool_system"
        if str(tool_system) not in sys.path:
            sys.path.insert(0, str(tool_system))
        import bfcl_mt_agent as MT
        catalogue = MT.build_catalogue(list(specs.values()))
        agent = _prior_agent(catalogue)
        agent.match_method(query)
        return {name: score for score, name in agent.last_ranked}
    except Exception:
        return {}


def _prior_columns(names, prior):
    """The two prior columns for an already-cached row."""
    from organ.method_select import _normalise
    scores = {k: max(0.0, float(v)) for k, v in (prior or {}).items()}
    norm = _normalise(scores)
    order = sorted(names, key=lambda n: (-scores.get(n, 0.0), n))
    rank = {name: i + 1 for i, name in enumerate(order)}
    return np.asarray([[norm.get(n, 0.0),
                        (1.0 / rank[n]) if scores.get(n) else 0.0]
                       for n in names], dtype=np.float64)


def load_rows(paths):
    """[(source, query, specs, gold_names)] from the JSONL sources."""
    from training.eval_guard import (
        benchmark_index, refuse_training_source, sanitize_tool_name, schema_hash,
    )

    benchmark_names, benchmark_hashes = benchmark_index()
    rows = []
    for path in paths:
        path = refuse_training_source(path)
        source = Path(path).stem
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                query = str(row.get("query") or "").strip()
                funcs = row.get("functions") or []
                if benchmark_hashes and any(
                        isinstance(fn, dict)
                        and schema_hash(fn) in benchmark_hashes
                        for fn in funcs):
                    continue
                specs = {str(fn.get("name")): fn for fn in funcs
                         if isinstance(fn, dict) and fn.get("name")}
                if specs and any(
                        name in benchmark_names
                        or sanitize_tool_name(name) in benchmark_names
                        for name in specs):
                    continue
                gold = {str(c.get("name")) for c in (row.get("calls") or [])
                        if isinstance(c, dict) and c.get("name") in specs}
                if query and specs and gold:
                    rows.append((source, query, specs, gold))
    return rows


def build_dataset(selector, rows, cache=None, use_prior=True):
    """Per-row (source, X, gold index mask), with an optional npz cache."""
    cached = {}
    if cache and Path(cache).is_file():
        data = np.load(cache, allow_pickle=True)
        for key in data.files:
            cached[key] = data[key]
    out = []
    dirty = False
    saved = len(cached)
    for i, (source, query, specs, gold) in enumerate(rows):
        key = "r%d" % i
        if key + "_X" in cached:
            names = list(cached[key + "_names"])
            X = cached[key + "_X"][:, :BASE_WIDTH]
            if use_prior:
                X = np.hstack([X, _prior_columns(
                    names, parent_prior(query, specs))])
        else:
            prior = parent_prior(query, specs) if use_prior else None
            names, X = selector.feature_matrix(query, specs, prior=prior)
            names = np.asarray(names, dtype=object)
            cached[key + "_names"] = names
            cached[key + "_X"] = X[:, :BASE_WIDTH]
            dirty = True
            if (i + 1) % 100 == 0:
                print("  features %d/%d" % (i + 1, len(rows)), flush=True)
                # checkpoint: an hour of embeddings must survive a kill
                if cache and len(cached) - saved >= 200:
                    np.savez(cache, **cached)
                    saved = len(cached)
        y = np.asarray([1.0 if n in gold else 0.0 for n in names])
        if y.sum() == 0:
            continue
        out.append({"source": source, "X": X, "y": y, "names": list(names)})
    if cache and dirty:
        np.savez(cache, **cached)
    return out


def standardize(train, dev):
    X = np.concatenate([r["X"] for r in train]) if train else np.zeros((1, len(FEATURE_NAMES)))
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-6] = 1.0
    for part in (train, dev):
        for r in part:
            r["Z"] = (r["X"] - mu) / sd
    return mu, sd


def predict(z, w, b):
    return z @ w + b


def metrics(rows, w, b):
    top1 = top6 = n = 0
    rr = 0.0
    for r in rows:
        order = np.argsort(-(predict(r["Z"], w, b)), kind="stable")
        pos = [i + 1 for i, idx in enumerate(order) if r["y"][idx] > 0]
        if not pos:
            continue
        n += 1
        best = min(pos)
        rr += 1.0 / best
        top1 += 1 if best == 1 else 0
        gold = {int(i) for i in np.nonzero(r["y"])[0]}
        top6 += 1 if gold <= set(int(i) for i in order[:6]) else 0
    n = max(1, n)
    return {"n": n, "top1": top1 / n, "top6": top6 / n, "mrr": rr / n}


def single_feature_metrics(rows, column):
    w = np.zeros(len(FEATURE_NAMES))
    w[column] = 1.0
    return metrics(rows, w, 0.0)


def train(rows, epochs=60, lr=0.05, l2=1e-4, seed=0):
    """Listwise softmax over each row's candidates; returns (w, b)."""
    rng = np.random.default_rng(seed)
    w = np.zeros(len(FEATURE_NAMES))
    b = 0.0
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    mb = 0.0
    vb = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    order = np.arange(len(rows))
    for epoch in range(epochs):
        rng.shuffle(order)
        for idx in order:
            r = rows[int(idx)]
            z = predict(r["Z"], w, b)
            z = z - z.max()
            p = np.exp(z)
            p /= p.sum()
            y = r["y"] / r["y"].sum()
            g = p - y
            gw = r["Z"].T @ g + l2 * w
            gb = float(g.sum())
            step += 1
            m = beta1 * m + (1 - beta1) * gw
            v = beta2 * v + (1 - beta2) * (gw * gw)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb * gb)
            mh = m / (1 - beta1 ** step)
            vh = v / (1 - beta2 ** step)
            w -= lr * mh / (np.sqrt(vh) + eps)
            b -= lr * (mb / (1 - beta1 ** step)) / (
                np.sqrt(vb / (1 - beta2 ** step)) + eps)
    return w, b


def leave_one_source_out(data, epochs, lr, l2, save_folds=""):
    sources = sorted({r["source"] for r in data})
    results = {}
    for held in sources:
        train_rows = [r for r in data if r["source"] != held]
        dev_rows = [r for r in data if r["source"] == held]
        mu, sd = standardize(train_rows, dev_rows)
        w, b = train(train_rows, epochs=epochs, lr=lr, l2=l2)
        if save_folds:
            fold_dir = Path(save_folds)
            fold_dir.mkdir(parents=True, exist_ok=True)
            MethodSelector(w=w, b=b, mean=mu, std=sd).save(
                fold_dir / ("%s.npz" % held))
        got = metrics(dev_rows, w, b)
        cq = single_feature_metrics(dev_rows, FEATURE_NAMES.index("cq_cos"))
        lex = single_feature_metrics(dev_rows, FEATURE_NAMES.index("lex"))
        bm = single_feature_metrics(dev_rows, FEATURE_NAMES.index("bm25"))
        results[held] = {"selector": got, "cq": cq, "lex": lex, "bm25": bm}
        print("%-22s n=%4d  selector top1=%5.1f%% top6=%5.1f%% mrr=%.3f | "
              "cq top1=%5.1f%% | lex top1=%5.1f%% | bm25 top1=%5.1f%%"
              % (held, got["n"], 100 * got["top1"], 100 * got["top6"],
                 got["mrr"], 100 * cq["top1"], 100 * lex["top1"],
                 100 * bm["top1"]), flush=True)
    means = {k: float(np.mean([r[k]["top1"] for r in results.values()]))
             for k in ("selector", "cq", "lex", "bm25")}
    print("mean top1 over sources: %s"
          % {k: round(100 * v, 1) for k, v in means.items()})
    return results, means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--out", default=str(ROOT / "organ" / "method_select.npz"))
    ap.add_argument("--cache", default="")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-cq", action="store_true")
    ap.add_argument("--no-prior", action="store_true")
    ap.add_argument("--save-folds", default="")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    rows = load_rows(args.source)
    if args.limit:
        rows = rows[:args.limit]
    print("rows: %d from %d sources" % (len(rows), len(args.source)))
    selector = MethodSelector()
    if args.no_cq:
        selector._cq_scores = lambda query, specs: None
    data = build_dataset(selector, rows, cache=args.cache or None,
                         use_prior=not args.no_prior)
    print("usable rows: %d" % len(data))

    results, means = leave_one_source_out(data, args.epochs, args.lr, args.l2,
                                          save_folds=args.save_folds)

    # final model on everything, for deployment
    all_rows = data
    mu, sd = standardize(all_rows, [])
    w, b = train(all_rows, epochs=args.epochs, lr=args.lr, l2=args.l2)
    final = MethodSelector(w=w, b=b, mean=mu, std=sd)
    out = final.save(Path(args.out))
    report = {"sources": {k: v for k, v in results.items()},
              "mean_top1": means,
              "weights": {name: float(w[i]) for i, name in
                          enumerate(FEATURE_NAMES)},
              "bias": float(b), "out": str(out)}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))
    print("weights: %s" % json.dumps(report["weights"]))
    print("saved %s" % out)


if __name__ == "__main__":
    main()
