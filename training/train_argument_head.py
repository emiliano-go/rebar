"""Train the schema-conditioned argument candidate head.

Uses OpenFunctions-style function-call train rows (not BFCL eval data).  For
each target call argument, typed candidates from the local extractor are
labelled positive when they match the gold value and negative otherwise.
"""
from __future__ import annotations

import argparse
import ast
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
from training.train_function_call_head import (  # noqa: E402
    _parse_functions,
    _spec_from_function,
    _target_name,
)
from organ.function_call_head import argument_features, _value_norm  # noqa: E402


def _call_keywords(output):
    try:
        node = ast.parse(str(output), mode="eval").body
    except Exception:
        return None
    if not isinstance(node, ast.Call):
        return None
    out = {}
    for kw in node.keywords:
        if kw.arg:
            try:
                out[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                try:
                    out[kw.arg] = ast.unparse(kw.value)
                except Exception:
                    pass
    return out


def build_rows(path: Path, limit: int):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if len(rows) >= limit:
                break
            try:
                row = json.loads(line)
            except Exception:
                continue
            query = str(row.get("Instruction") or "").strip()
            funcs = _parse_functions(row.get("Functions"))
            if not query or not funcs:
                continue
            target = None
            target_spec = None
            for fn in funcs[:8]:
                name = _target_name(fn, row.get("Output"))
                if name and name == str(fn.get("api_name") or fn.get("name") or ""):
                    target = fn
                    target_spec = _spec_from_function(fn)
                    break
            if target is None or target_spec is None:
                continue
            call_args = None
            for out in row.get("Output") or []:
                kw = _call_keywords(out)
                if kw is not None:
                    call_args = kw
                    break
            if not call_args:
                continue
            rows.append((query, target_spec, call_args))
    return rows


def candidate_features(query, spec, call_args):
    props = (spec.get("parameters") or {}).get("properties") or {}
    required = set((spec.get("parameters") or {}).get("required") or [])
    candidates = typed_candidates(query)
    if not candidates:
        return []
    out = []
    for field, target in call_args.items():
        decl = props.get(field) or {}
        want = _value_norm(target)
        positives = [c for c in candidates if _value_norm(c.get("value")) == want]
        if not positives:
            continue
        for cand in candidates:
            label = 1 if _value_norm(cand.get("value")) == want else 0
            out.append((argument_features(
                query, field, decl, cand, field in required), label))
    return out


def train(examples, seed=0, epochs=60, lr=0.1):
    import torch

    rng = random.Random(seed)
    rng.shuffle(examples)
    cut = max(1, int(len(examples) * 0.8))
    train_rows, dev_rows = examples[:cut], examples[cut:]
    X = np.asarray([x for x, _ in train_rows], dtype=np.float32)
    y = np.asarray([y for _, y in train_rows], dtype=np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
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
            xt @ w + b, yt, pos_weight=pos_weight
        )
        loss.backward()
        opt.step()
    return (
        w.detach().cpu().numpy(),
        float(b.detach().cpu().item()),
        mean,
        std,
        train_rows,
        dev_rows,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/gorilla/openfunctions/openfunctions-v1/gorilla_openfunctions_v1_train.json")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--out", default=str(ROOT / "models" / "function_call_head" / "argument_head.npz"))
    args = ap.parse_args()
    rows = build_rows(Path(args.data), args.limit)
    examples = []
    for query, spec, call_args in rows:
        examples.extend(candidate_features(query, spec, call_args))
    if not examples:
        raise SystemExit("no candidate examples")
    w, b, mean, std, train_rows, dev_rows = train(examples)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, w=w, b=np.array(b, dtype=np.float32), mean=mean, std=std,
        threshold=np.array(0.5),
    )
    print(json.dumps({
        "rows": len(rows),
        "candidate_rows": len(examples),
        "train": len(train_rows),
        "dev": len(dev_rows),
        "weights": str(out),
    }))


if __name__ == "__main__":
    main()
