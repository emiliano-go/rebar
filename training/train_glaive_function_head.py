"""Train the schema-conditioned selection and argument heads on Glaive.

Glaive function-calling v2 is an open-use dataset downloaded from Hugging Face
and stored under TMP; this script only reads the local prepared JSONL, never
the BFCL evaluation files.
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
for p in (str(ROOT), str(ROOT / "core_py"), str(ROOT / "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_py.extraction_bind import typed_candidates  # noqa: E402
from organ.function_call_head import (  # noqa: E402
    SchemaFunctionCallHead,
    _value_norm,
    argument_features,
)


def load_rows(path: Path):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except Exception:
                continue
            query = str(row.get("query") or "").strip()
            funcs = row.get("functions") or []
            target = row.get("target")
            args = row.get("args") or {}
            if not target and row.get("calls"):
                first = row["calls"][0]
                target = first.get("name")
                args = first.get("args") or {}
            if not query or not funcs or not target:
                continue
            rows.append((query, funcs, target, args))
    return rows


def train_selection(rows, head, seed=0, epochs=30, lr=0.05):
    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)
    rng.shuffle(rows)
    cut = max(1, int(len(rows) * 0.8))
    train_rows, dev_rows = rows[:cut], rows[cut:]

    def embed(subset):
        data = []
        for query, funcs, target, _args in subset:
            by_name = {f.get("name"): f for f in funcs if f.get("name")}
            names = list(by_name)[:8]
            if target not in names:
                names = [target] + names[:7]
            q = head.embed_query(query)
            ts = [head.embed_tool(n, by_name[n]) for n in names]
            data.append((q, ts, names.index(target)))
        return data

    tr = embed(train_rows)
    dv = embed(dev_rows)
    if not tr or not dv:
        return None

    def acc(data, A=None):
        hits = 0
        with torch.no_grad():
            for q, ts, idx in data:
                qv = torch.tensor(q, dtype=torch.float32)
                tv = torch.tensor(np.stack(ts), dtype=torch.float32)
                if A is not None:
                    qv = A @ qv
                if int((tv @ qv).argmax()) == idx:
                    hits += 1
        return hits / len(data)

    before = acc(dv)
    A = torch.eye(tr[0][0].shape[0], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([A], lr=lr)
    for _ in range(epochs):
        rng.shuffle(tr)
        for q, ts, idx in tr:
            qv = torch.tensor(q, dtype=torch.float32)
            tv = torch.tensor(np.stack(ts), dtype=torch.float32)
            loss = F.cross_entropy(((A @ qv) @ tv.T).unsqueeze(0),
                                   torch.tensor([idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    after = acc(dv, A)
    return A.detach().cpu().numpy(), before, after, len(tr), len(dv)


def build_argument_groups(rows):
    groups = []
    for query, funcs, target, args in rows:
        spec = next((f for f in funcs if f.get("name") == target), None)
        if not spec or not args:
            continue
        props = (spec.get("parameters") or {}).get("properties") or {}
        required = set((spec.get("parameters") or {}).get("required") or [])
        cands = typed_candidates(query)
        if not cands:
            continue
        for field, val in args.items():
            want = _value_norm(val)
            if not any(_value_norm(c.get("value")) == want for c in cands):
                continue
            feats = [
                argument_features(query, field, props.get(field) or {},
                                  c, field in required)
                for c in cands
            ]
            labels = [1 if _value_norm(c.get("value")) == want else 0
                      for c in cands]
            groups.append((feats, labels, field))
    return groups


def train_arguments(groups, seed=0, epochs=80, lr=0.1):
    import torch

    rng = random.Random(seed)
    rng.shuffle(groups)
    cut = max(1, int(len(groups) * 0.8))
    tr, dv = groups[:cut], groups[cut:]
    X = np.asarray([x for g, _ls, _f in tr for x in g], dtype=np.float32)
    y = np.asarray([l for _g, ls, _f in tr for l in ls], dtype=np.float32)
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std < 1e-6] = 1.0
    Xn = (X - mean) / std
    w = torch.zeros(Xn.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos_weight = torch.tensor([max(1.0, (len(y) - y.sum()) / max(1.0, y.sum()))])
    opt = torch.optim.Adam([w, b], lr=lr)
    xt = torch.tensor(Xn, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            xt @ w + b, yt, pos_weight=pos_weight)
        loss.backward()
        opt.step()
    w_np = w.detach().cpu().numpy()
    b_np = float(b.detach().cpu().item())

    def top1(groups):
        hits = total = 0
        for feats, labels, _field in groups:
            if 1 not in labels:
                continue
            scores = []
            for f in feats:
                arr = (np.asarray(f, dtype=np.float32) - mean) / std
                z = float(np.dot(w_np, arr) + b_np)
                scores.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z)))))
            if int(np.argmax(scores)) == labels.index(1):
                hits += 1
            total += 1
        return hits / max(1, total)

    return w_np, b_np, mean, std, top1(dv), len(tr), len(dv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/agent-work/tmp/glaive_fc_60k.jsonl")
    ap.add_argument("--out-dir", default=str(ROOT / "models" / "function_call_head"))
    ap.add_argument("--epochs", type=int, default=25)
    args = ap.parse_args()
    rows = load_rows(Path(args.data))
    if not rows:
        raise SystemExit("no Glaive rows")
    head = SchemaFunctionCallHead(projection=None)
    sel = train_selection(rows, head, epochs=args.epochs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"rows": len(rows)}
    if sel is not None:
        A, before, after, ntr, ndv = sel
        np.savez(out_dir / "glaive_selection.npz", A=A)
        report["selection"] = {"identity_dev": before, "trained_dev": after,
                               "train": ntr, "dev": ndv}
    groups = build_argument_groups(rows)
    if groups:
        w, b, mean, std, top1, ntr, ndv = train_arguments(groups)
        np.savez(out_dir / "glaive_argument.npz", w=w, b=np.array(b, dtype=np.float32),
                 mean=mean, std=std, threshold=np.array(0.5))
        report["argument"] = {"groups": len(groups), "heldout_top1": top1,
                              "train": ntr, "dev": ndv}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
