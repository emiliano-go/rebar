"""Train the value-completion gate on open schema pairs.

The organ (``organ/value_completion.py``) generates typed candidates; this
script learns which candidate to trust.  For every argument of every call it
labels each candidate against the gold value, extracts the organ's inference
features and fits a pairwise logistic ranker: the correct candidate should
score above the wrong ones for the *same* argument.  That objective is the
one the runtime decision actually needs (top-1 per argument), unlike plain
binary classification which is dominated by the many easy negatives.

Data boundary: Savant is quarantined because its schemas copy BFCL.  Build open
rows with ``training/rebuild_open_schema_rows.py``; BFCL names and exact schema
hashes are removed with ``training.eval_guard`` before anything is built.

Usage:
    /home/eclipse/.venvs/rebar-gpu/bin/python training/train_value_completion.py \
        --data /data/agent-work/open_schema_rows/open_schema_rows.jsonl \
        --out organ/value_completion_weights.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organ.value_completion import (  # noqa: E402
    FEATURES,
    PRIOR_WEIGHTS,
    ValueGate,
    Candidate,
    _family,
    _feature_dict,
    generate_candidates,
)


def _sanitize(name: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def _functions(row: dict) -> list[dict]:
    funcs = row.get("functions") or row.get("tools") or []
    if isinstance(funcs, dict):
        funcs = [v[0] if isinstance(v, (tuple, list)) else v
                 for v in funcs.values()]
    out = []
    for fn in funcs:
        if isinstance(fn, (tuple, list)) and fn:
            fn = fn[0]
        if isinstance(fn, dict) and "function" in fn \
                and isinstance(fn["function"], dict):
            fn = fn["function"]
        if isinstance(fn, dict) and fn.get("name"):
            out.append(fn)
    return out


def _calls(row: dict) -> list[dict]:
    calls = row.get("calls")
    if calls is None and row.get("target"):
        calls = [{"name": row["target"], "args": row.get("args") or {}}]
    out = []
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        name = call.get("name") or call.get("function") or call.get("tool")
        args = call.get("args")
        if args is None:
            args = call.get("arguments") or call.get("parameters") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if name:
            out.append({"name": str(name), "args": dict(args or {})})
    return out


def _props(fn: dict) -> dict:
    params = fn.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    return props if isinstance(props, dict) else {}


def values_equal(a, b) -> bool:
    if isinstance(b, bool):
        return isinstance(a, bool) and a == b
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return abs(float(a) - float(b)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(
            values_equal(x, y) for x, y in zip(a, b))
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a) == set(b) and all(
            values_equal(a[k], b[k]) for k in b)
    return str(a).strip().lower() == str(b).strip().lower()


def load_rows(paths, exclude: set[str], limit: int = 0) -> list[dict]:
    from training.eval_guard import (
        benchmark_index, refuse_training_source, schema_hash,
    )

    benchmark_names, benchmark_hashes = benchmark_index()
    exclude = set(exclude or ()) | benchmark_names
    rows = []
    for path in paths:
        path = Path(refuse_training_source(path))
        if not path.is_file():
            continue
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            funcs = _functions(row)
            calls = _calls(row)
            query = str(row.get("query") or row.get("Instruction")
                        or row.get("prompt") or "").strip()
            if not funcs or not calls or not query:
                continue
            if benchmark_hashes and any(
                    isinstance(fn, dict)
                    and schema_hash(fn) in benchmark_hashes
                    for fn in funcs):
                continue
            names = {str(f["name"]) for f in funcs}
            names |= {_sanitize(n) for n in names}
            if exclude and names & exclude:
                continue
            rows.append({"query": query, "functions": funcs, "calls": calls})
            if limit and len(rows) >= limit:
                return rows
    return rows


def build_groups(rows, rng: random.Random, current_prob: float = 0.5):
    """One group per (row, call, argument): candidates, labels, features."""
    groups = []
    stats = {"args": 0, "with_positive": 0, "candidates": 0,
             "current_simulated": 0}
    for row in rows:
        query = row["query"]
        by_name = {str(f["name"]): f for f in row["functions"]}
        by_name.update({_sanitize(k): v for k, v in list(by_name.items())})
        for call in row["calls"]:
            fn = by_name.get(str(call["name"])) \
                or by_name.get(_sanitize(str(call["name"])))
            if fn is None:
                continue
            props = _props(fn)
            for field, gold in call["args"].items():
                decl = props.get(field)
                if decl is None or gold is None:
                    continue
                stats["args"] += 1
                cands = generate_candidates(query, field, decl)
                if not cands:
                    continue
                current = None
                if rng.random() < current_prob:
                    current = rng.choice(cands).value
                    stats["current_simulated"] += 1
                pool = list(cands)
                if current is not None:
                    pool.append(Candidate(value=current, mode="current",
                                          span=None, surface=str(current)))
                ctx = {"query": query, "field": field, "decl": decl,
                       "candidates": cands, "required": False,
                       "current": current}
                lab = []
                feats = []
                for cand in pool:
                    feats.append(_feature_dict(cand, ctx))
                    lab.append(1 if values_equal(cand.value, gold) else 0)
                if not any(lab):
                    continue
                stats["with_positive"] += 1
                stats["candidates"] += len(pool)
                groups.append({
                    "X": np.asarray([[f[name] for name in FEATURES]
                                     for f in feats], dtype=np.float64),
                    "y": np.asarray(lab, dtype=np.float64),
                    "family": _family(decl),
                    "field": field,
                })
    return groups, stats


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def pairwise_loss_grad(W, groups, l2: float, max_neg: int = 8,
                       rng: random.Random | None = None):
    """Logistic ranking loss: one positive should beat sampled negatives."""
    grad = np.zeros_like(W)
    loss = 0.0
    pairs = 0
    for group in groups:
        X, y = group["X"], group["y"]
        pos = np.flatnonzero(y > 0)
        neg = np.flatnonzero(y <= 0)
        if not len(pos) or not len(neg):
            continue
        if len(neg) > max_neg and rng is not None:
            neg = np.asarray(rng.sample(list(neg), max_neg))
        for i in pos:
            for j in neg:
                diff = X[i] - X[j]
                z = float(diff @ W)
                loss += math.log1p(math.exp(-z)) if z < 30 else 0.0
                g = -_sigmoid(-z)
                grad += g * diff
                pairs += 1
    if pairs:
        loss = loss / pairs + 0.5 * l2 * float(W @ W)
        grad = grad / pairs + l2 * W
    return loss, grad, pairs


def evaluate(groups, gate: ValueGate, threshold: float = 0.5) -> dict:
    """Top-1 accuracy per argument, plus precision/coverage when emitting."""
    hits = total = emitted = correct = 0
    by_family: dict[str, list[int]] = {}
    for group in groups:
        X, y = group["X"], group["y"]
        scores = np.asarray([
            _sigmoid(sum(gate.weights.get(name, 0.0) * v
                         for name, v in zip(FEATURES, row)))
            for row in X])
        best = int(np.argmax(scores))
        family = group["family"]
        slot = by_family.setdefault(family, [0, 0])
        total += 1
        slot[1] += 1
        if y[best] > 0:
            hits += 1
            slot[0] += 1
        if scores[best] >= threshold:
            emitted += 1
            if y[best] > 0:
                correct += 1
    return {
        "groups": total,
        "top1": hits / max(1, total),
        "coverage": emitted / max(1, total),
        "precision": correct / max(1, emitted),
        "by_family": {k: v[0] / max(1, v[1]) for k, v in by_family.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default=str(ROOT / "organ" /
                                        "value_completion_weights.json"))
    ap.add_argument("--metrics-out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--max-neg", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", default="")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    from training.eval_guard import bfcl_eval_function_names

    exclude = bfcl_eval_function_names()
    print("eval_guard: %d BFCL function names excluded" % len(exclude),
          flush=True)

    rows = load_rows(args.data, exclude, limit=args.limit)
    print("rows %d" % len(rows), flush=True)
    if len(rows) < 20:
        raise SystemExit("not enough rows")
    rng.shuffle(rows)
    cut = max(1, int(len(rows) * (1.0 - args.val_ratio)))
    train_rows, val_rows = rows[:cut], rows[cut:]
    train_groups, train_stats = build_groups(train_rows, rng)
    val_groups, val_stats = build_groups(val_rows, random.Random(args.seed + 1))
    print("train %s" % train_stats, flush=True)
    print("val %s" % val_stats, flush=True)
    if not train_groups:
        raise SystemExit("no training groups")

    W = np.zeros(len(FEATURES), dtype=np.float64)
    if args.init:
        with open(args.init, encoding="utf-8") as fh:
            init = json.load(fh)
        W = np.asarray([init.get("weights", {}).get(name, 0.0)
                        for name in FEATURES], dtype=np.float64)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    beta1, beta2 = 0.9, 0.999
    for epoch in range(1, args.epochs + 1):
        loss, grad, pairs = pairwise_loss_grad(
            W, train_groups, args.l2, args.max_neg, rng)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        mhat = m / (1 - beta1 ** epoch)
        vhat = v / (1 - beta2 ** epoch)
        W -= args.lr * mhat / (np.sqrt(vhat) + 1e-8)
        if epoch % 50 == 0 or epoch == 1:
            gate = ValueGate(dict(zip(FEATURES, W.tolist())))
            val = evaluate(val_groups, gate)
            print("epoch %d loss %.4f pairs %d | val top1 %.3f prec %.3f "
                  "cov %.3f" % (epoch, loss, pairs, val["top1"],
                                val["precision"], val["coverage"]),
                  flush=True)

    learned = ValueGate(dict(zip(FEATURES, W.tolist())))
    prior = ValueGate(dict(PRIOR_WEIGHTS))
    metrics = {
        "train": train_stats, "val": val_stats,
        "prior": evaluate(val_groups, prior),
        "learned": evaluate(val_groups, learned),
        "learned_at_0.6": evaluate(val_groups, learned, threshold=0.6),
        "learned_at_0.7": evaluate(val_groups, learned, threshold=0.7),
        "features": list(FEATURES),
        "weights": {name: round(float(w), 5)
                    for name, w in zip(FEATURES, W.tolist())},
    }
    learned.save(args.out)
    metrics_path = args.metrics_out or str(Path(args.out).with_suffix(
        ".metrics.json"))
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=1, sort_keys=True)
    print("prior  %s" % json.dumps(metrics["prior"], sort_keys=True),
          flush=True)
    print("learned %s" % json.dumps(metrics["learned"], sort_keys=True),
          flush=True)
    print("saved %s and %s" % (args.out, metrics_path), flush=True)


if __name__ == "__main__":
    main()
