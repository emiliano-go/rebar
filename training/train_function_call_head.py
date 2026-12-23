"""Train the optional schema-conditioned projection for the function-call head.

The frozen 4-head core already produces query and schema embeddings.  This
script learns a linear query projection from tool-calling train data so the
same head can be calibrated for function selection without touching the
frozen encoder.  Evaluation is on a held-out split of the training source; it
does not touch BFCL eval data.
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organ.function_call_head import SchemaFunctionCallHead  # noqa: E402


def _parse_functions(raw_functions):
    out = []
    for raw in raw_functions or []:
        try:
            val = ast.literal_eval(raw) if isinstance(raw, str) else raw
        except Exception:
            continue
        if isinstance(val, dict):
            out.append(val)
    return out


def _spec_from_function(fn):
    name = str(fn.get("api_name") or fn.get("name") or "").strip()
    desc = str(fn.get("description") or "")
    params = fn.get("parameters")
    props = {}
    required = []
    if isinstance(params, dict):
        if isinstance(params.get("properties"), dict):
            props = params.get("properties") or {}
            required = list(params.get("required") or [])
        else:
            for k, v in params.items():
                if k in ("required", "optional") and isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict) and item.get("name"):
                            props[item["name"]] = item
                            if k == "required":
                                required.append(item["name"])
                elif isinstance(v, dict):
                    props[k] = v
    elif isinstance(params, list):
        for item in params:
            if isinstance(item, dict) and item.get("name"):
                props[item["name"]] = item
    return {
        "name": name,
        "description": desc,
        "parameters": {
            "type": "object",
            "properties": props,
            "required": required,
        },
    }


def _target_name(fn, outputs):
    api = str(fn.get("api_name") or fn.get("name") or "")
    short = api.rsplit(".", 1)[-1]
    for out in outputs or []:
        text = str(out)
        if api and api in text:
            return api
        if short and short in text:
            return api
    return None


def load_examples(path: Path, limit: int):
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
            outputs = row.get("Output") or []
            funcs = _parse_functions(row.get("Functions"))
            if not query or not funcs:
                continue
            candidates = {}
            target = None
            for fn in funcs[:8]:
                spec = _spec_from_function(fn)
                name = str(spec.get("name") or "")
                if not name:
                    continue
                candidates[name] = spec
                if target is None:
                    target = _target_name(fn, outputs)
            if target is None or target not in candidates:
                continue
            rows.append((query, candidates, target))
    return rows


def _embed_dataset(head: SchemaFunctionCallHead, rows, max_tools=8):
    data = []
    for query, specs, target in rows:
        names = list(specs)[:max_tools]
        if target not in names:
            names = [target] + names[: max_tools - 1]
        try:
            q = head.embed_query(query)
            ts = [head.embed_tool(n, specs[n]) for n in names]
        except Exception:
            continue
        data.append((q, ts, names.index(target), len(names)))
    return data


def _eval(identity_scores, data):
    hits = 0
    for (q, ts, target, _n), scores in zip(data, identity_scores):
        if int(np.argmax(scores)) == target:
            hits += 1
    return hits / max(1, len(data))


def train(data, epochs=20, lr=1e-3, seed=0):
    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)
    rng.shuffle(data)
    cut = max(1, int(len(data) * 0.8))
    train_rows, dev_rows = data[:cut], data[cut:]
    A = torch.eye(data[0][0].shape[0], dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([A], lr=lr)
    for epoch in range(epochs):
        rng.shuffle(train_rows)
        total = 0.0
        for q_np, ts_np, target, _n in train_rows:
            q = torch.tensor(q_np, dtype=torch.float32)
            ts = torch.tensor(np.stack(ts_np), dtype=torch.float32)
            scores = (A @ q) @ ts.T
            loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([target]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
    def eval_rows(rows):
        hits = 0
        with torch.no_grad():
            for q_np, ts_np, target, _n in rows:
                q = torch.tensor(q_np, dtype=torch.float32)
                ts = torch.tensor(np.stack(ts_np), dtype=torch.float32)
                if int(((A @ q) @ ts.T).argmax()) == target:
                    hits += 1
        return hits / max(1, len(rows))
    return A.detach().cpu().numpy(), eval_rows(train_rows), eval_rows(dev_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/gorilla/openfunctions/openfunctions-v1/gorilla_openfunctions_v1_train.json")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "models" / "function_call_head" / "function_call_head.npz"))
    args = ap.parse_args()
    rows = load_examples(Path(args.data), args.limit)
    if not rows:
        raise SystemExit("no training examples")
    head = SchemaFunctionCallHead.from_weights(Path("/nonexistent"))
    data = _embed_dataset(head, rows)
    if not data:
        raise SystemExit("no embedded examples")
    identity = []
    for q, ts, _target, _n in data:
        identity.append(np.asarray(ts) @ q)
    before = _eval(identity, data)
    A, train_acc, dev_acc = train(data, epochs=args.epochs)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, A=A)
    print(json.dumps({
        "examples": len(data),
        "identity_top1": before,
        "train_top1": train_acc,
        "dev_top1": dev_acc,
        "weights": str(out),
    }))


if __name__ == "__main__":
    main()
