"""Train a query-level single-vs-multi-call mode router NN."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.turn_router import TurnRouter, TurnRouterConfig
from training.train_mt_pipeline import _load


def load(paths, seed=13):
    rows = []
    for path in paths:
        for r in _load(path):
            p = r.get("plan") or r.get("calls") or []
            if not p:
                continue
            rows.append((str(r.get("query") or ""), 0 if len(p) == 1 else 1))
    random.Random(seed).shuffle(rows)
    return rows


def evaluate(model, rows, device):
    n = c = 0
    for q, y in rows:
        pred = int(torch.argmax(model.logits([q], device=device)[0]).item())
        n += 1; c += int(pred == y)
    return {"n": n, "acc": c / max(1, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--valid", nargs="+", required=True)
    ap.add_argument("--out", default="models/mt_router/mode_router.pt")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device(args.device)
    train = load(args.train); valid = load(args.valid, seed=17)
    cfg = TurnRouterConfig(num_classes=2)
    model = TurnRouter(cfg).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters()
                             if p.requires_grad], lr=args.lr,
                            weight_decay=0.01)
    for epoch in range(args.epochs):
        model.train(); rng = random.Random(19 + epoch)
        order = list(range(len(train))); rng.shuffle(order)
        total = 0.0; nb = 0
        for i in range(0, len(order), args.batch):
            batch = [train[j] for j in order[i:i + args.batch]]
            qs = [q for q, _y in batch]
            ys = torch.tensor([y for _q, y in batch], device=device)
            logits = model.logits(qs, device=device)
            loss = F.cross_entropy(logits, ys)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += float(loss.detach()); nb += 1
        print("epoch", epoch + 1, "loss", round(total / max(1, nb), 4),
              json.dumps(evaluate(model, valid, device)), flush=True)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = {k: v for k, v in cfg.__dict__.items() if k != "tokenizer"}
    torch.save({"config": cfg_dict, "state_dict": model.state_dict()}, out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
