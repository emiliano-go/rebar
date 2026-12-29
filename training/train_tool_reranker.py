"""Train the cross-encoder tool reranker on synthetic ecosystems + open rows."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from organ.mt_retrieval import score_tool
from model.tool_reranker import RerankerConfig, ToolReranker
from training.train_mt_pipeline import _load


def _prepare_row(r, rng, max_candidates=12):
    funcs = r.get("functions") or []
    target = []
    for c in (r.get("plan") or r.get("calls") or []):
        if isinstance(c, dict):
            # Open controller rows use "name"; pipeline rows use "tool".
            name = c.get("name") or c.get("tool")
        else:
            name = c
        if name:
            target.append(str(name))
    target = [t for t in target if t]
    by_name = {str(f.get("name")): f for f in funcs
               if isinstance(f, dict) and f.get("name")}
    target = [t for t in target if t in by_name]
    if not target:
        return None
    tset = set(target)
    negs = [n for n in by_name if n not in tset]
    rng.shuffle(negs)
    chosen = list(dict.fromkeys(target)) + negs[:max(0, max_candidates - len(set(target)))]
    # ensure lexical hard negatives get a chance too
    scored = sorted([n for n in by_name if n not in tset],
                    key=lambda n: -score_tool(r.get("query", ""), by_name[n]))
    for n in scored:
        if n not in chosen and len(chosen) < max_candidates:
            chosen.append(n)
    rng.shuffle(chosen)
    docs = [by_name[n] for n in chosen]
    labels = [1.0 if n in tset else 0.0 for n in chosen]
    return {"query": str(r.get("query") or ""), "tools": docs,
            "labels": labels}


def build_pairs(paths, limit, seed=17, open_limit=1800, eco_limit=2600):
    rng = random.Random(seed)
    out = []
    for i, path in enumerate(paths):
        rows = list(_load(path))
        rng.shuffle(rows)
        lim = eco_limit if "ecosystem" in path else open_limit
        if limit:
            lim = min(lim, limit)
        before = len(out)
        for r in rows:
            if len(out) - before >= lim:
                break
            item = _prepare_row(r, rng)
            if item:
                out.append(item)
    rng.shuffle(out)
    return out


def _encode_batch(reranker, batch, device):
    texts = []
    spans = []
    for item in batch:
        start = len(texts)
        from model.tool_reranker import _tool_text
        texts.extend(_tool_text(item["query"], t) for t in item["tools"])
        spans.append((start, len(texts)))
    enc = reranker.tokenizer(texts, padding=True, truncation=True,
                             max_length=reranker.cfg.max_length,
                             return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        h = reranker.encoder(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
    extras = []
    from model.tool_reranker import lexical_features
    for item in batch:
        extras.extend(lexical_features(item["query"], t) for t in item["tools"])
    extras = torch.stack(extras).to(device)
    scores = reranker.head(torch.cat([pooled, extras], -1)).squeeze(-1)
    return scores, spans


def evaluate(reranker, data, device, limit=0):
    n = top1 = top3 = top10 = 0
    hit_any = 0
    for item in data[:limit] if limit else data:
        scores = reranker.score_pairs(item["query"], item["tools"], device=device)
        order = torch.argsort(scores, descending=True).cpu().tolist()
        labels = item["labels"]
        positives = {i for i, y in enumerate(labels) if y > 0}
        if not positives:
            continue
        n += 1
        ranked_pos = [i for i in order if i in positives]
        if order and order[0] in positives:
            top1 += 1
        if any(i in positives for i in order[:3]):
            top3 += 1
        if any(i in positives for i in order[:10]):
            top10 += 1
        hit_any += 1
    return {"n": n, "top1": top1 / max(1, n), "top3": top3 / max(1, n),
            "top10": top10 / max(1, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-paths", nargs="+", required=True)
    ap.add_argument("--valid-paths", nargs="+", required=True)
    ap.add_argument("--out", default="models/mt_reranker/tool_reranker.pt")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA required for reranker training")
    device = torch.device(args.device)
    train = build_pairs(args.train_paths, args.limit, seed=args.seed)
    valid = build_pairs(args.valid_paths, 500, seed=args.seed)
    print("reranker data", {"train": len(train), "valid": len(valid)}, flush=True)
    cfg = RerankerConfig()
    model = ToolReranker(cfg).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters()
                             if p.requires_grad], lr=args.lr,
                            weight_decay=0.01)
    for epoch in range(args.epochs):
        model.train()
        rng = random.Random(args.seed + epoch)
        idx = list(range(len(train)))
        rng.shuffle(idx)
        total = 0.0
        for bi in range(0, len(idx), args.batch):
            batch = [train[i] for i in idx[bi:bi + args.batch]]
            scores, spans = _encode_batch(model, batch, device)
            loss = scores.new_zeros(())
            for item, (a, b) in zip(batch, spans):
                s = scores[a:b]
                y = torch.tensor(item["labels"], device=device, dtype=torch.float32)
                y = y / y.sum().clamp(min=1.0)
                logp = F.log_softmax(s, -1)
                loss = loss - (y * logp).sum()
            loss = loss / max(1, len(batch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
        metrics = evaluate(model, valid, device)
        print("epoch", epoch + 1, "loss", round(total / max(1, len(train)),
                                                4), json.dumps(metrics),
              flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg_dict = {k: v for k, v in cfg.__dict__.items() if k != "tokenizer"}
    torch.save({"config": cfg_dict, "state_dict": model.state_dict()}, out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
