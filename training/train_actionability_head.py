#!/usr/bin/env python3
"""Train the schema-conditioned actionability head on open data.

All training runs on CUDA when available and the report records the device.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from organ.actionability_head import (  # noqa: E402
    ACTION_LABELS, CAP_LABELS, _DIM, _Model, _build_model_cls, build_input,
)
from organ.conversation_head import feature_indices  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for actionability head training")
DEVICE = torch.device("cuda")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pack(rows):
    texts, numerics = [], []
    for r in rows:
        text, num = build_input(r.get("query", ""), r.get("tools") or [],
                                pair=r.get("pair_scores"))
        texts.append(text)
        numerics.append(num)
    flat, offsets = [], []
    for text in texts:
        idx = feature_indices(text)
        offsets.append(len(flat))
        flat.extend(idx)
    return (np.asarray(flat, dtype=np.int64),
            np.asarray(offsets, dtype=np.int64),
            np.asarray(numerics, dtype=np.float32))


def make_batches(rows, flat, offsets, nums, batch_size, shuffle=True, seed=0):
    order = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), batch_size):
        ids = order[i:i + batch_size]
        sel_flat, sel_off, cur, pos = [], [], 0, []
        for j in ids:
            a = int(offsets[j])
            b = int(offsets[j + 1]) if j + 1 < len(offsets) else len(flat)
            sel_flat.extend(flat[a:b])
            cur += b - a
            pos.append(len(sel_flat) - (b - a))
        yield (ids,
               torch.tensor(sel_flat, dtype=torch.long, device=DEVICE),
               torch.tensor(pos, dtype=torch.long, device=DEVICE),
               torch.tensor(nums[ids], dtype=torch.float32, device=DEVICE))


def labels(rows):
    ai = {a: i for i, a in enumerate(ACTION_LABELS)}
    ci = {c: i for i, c in enumerate(CAP_LABELS)}
    return (np.asarray([ai.get(r.get("action"), 0) for r in rows], dtype=np.int64),
            np.asarray([ci.get(r.get("capability"), 0) for r in rows], dtype=np.int64))


def train_classes(rows):
    a, c = labels(rows)
    aw = np.zeros(len(ACTION_LABELS))
    cw = np.zeros(len(CAP_LABELS))
    for i in range(len(ACTION_LABELS)):
        n = int((a == i).sum())
        aw[i] = 1.0 / max(1, n)
    for i in range(len(CAP_LABELS)):
        n = int((c == i).sum())
        cw[i] = 1.0 / max(1, n)
    aw = aw / aw.mean()
    cw = cw / cw.mean()
    return (torch.tensor(aw, dtype=torch.float32, device=DEVICE),
            torch.tensor(cw, dtype=torch.float32, device=DEVICE))


def evaluate(model, rows, flat, offsets, nums, mean, std):
    model.eval()
    a_true, c_true = labels(rows)
    a_pred, c_pred = [], []
    with torch.no_grad():
        for ids, idx, off, num in make_batches(
                rows, flat, offsets, nums, 128, shuffle=False):
            num = (num - torch.tensor(mean, device=DEVICE)) / torch.tensor(std, device=DEVICE)
            al, cl = model(idx, off, num)
            a_pred.extend(al.argmax(dim=-1).cpu().tolist())
            c_pred.extend(cl.argmax(dim=-1).cpu().tolist())
    a_pred = np.asarray(a_pred); c_pred = np.asarray(c_pred)
    res = {"n": len(rows), "action_accuracy": float((a_pred == a_true).mean()),
           "capability_accuracy": float((c_pred == c_true).mean())}
    for i, name in enumerate(ACTION_LABELS):
        tp = int(((a_pred == i) & (a_true == i)).sum())
        pred = int((a_pred == i).sum()); true = int((a_true == i).sum())
        res[f"action_{name}_precision"] = tp / max(1, pred)
        res[f"action_{name}_recall"] = tp / max(1, true)
    for i, name in enumerate(CAP_LABELS):
        tp = int(((c_pred == i) & (c_true == i)).sum())
        pred = int((c_pred == i).sum()); true = int((c_true == i).sum())
        res[f"cap_{name}_precision"] = tp / max(1, pred)
        res[f"cap_{name}_recall"] = tp / max(1, true)
    # Normal open requests must not be falsely blocked.
    ok = (a_true == ACTION_LABELS.index("call")) & (
        c_true == CAP_LABELS.index("satisfiable"))
    blocked = (c_pred != CAP_LABELS.index("satisfiable")) | (
        a_pred == ACTION_LABELS.index("no_call"))
    res["false_block_rate"] = float((blocked & ok).sum() / max(1, ok.sum()))
    # Missing-method metrics specifically.
    mm = CAP_LABELS.index("missing_method")
    tp = int(((c_pred == mm) & (c_true == mm)).sum())
    res["missing_method_precision"] = tp / max(1, int((c_pred == mm).sum()))
    res["missing_method_recall"] = tp / max(1, int((c_true == mm).sum()))
    # Missing-param clarification recall.
    mp = CAP_LABELS.index("missing_param")
    tp = int(((c_pred == mp) & (c_true == mp)).sum())
    res["missing_param_precision"] = tp / max(1, int((c_pred == mp).sum()))
    res["missing_param_recall"] = tp / max(1, int((c_true == mp).sum()))
    # No-call precision.
    nc = ACTION_LABELS.index("no_call")
    tp = int(((a_pred == nc) & (a_true == nc)).sum())
    res["no_call_precision"] = tp / max(1, int((a_pred == nc).sum()))
    res["no_call_recall"] = tp / max(1, int((a_true == nc).sum()))
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/data/agent-work/tmp/actionability_train_scored.jsonl")
    ap.add_argument("--eval", default="/data/agent-work/tmp/actionability_eval_scored.jsonl")
    ap.add_argument("--out", default=str(ROOT / "models" / "actionability_head" / "actionability_head.pt"))
    ap.add_argument("--report", default="/data/agent-work/tmp/actionability_head_report.json")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    train = read_jsonl(args.train); ev = read_jsonl(args.eval)
    ev_a_true, ev_c_true = labels(ev)
    tr_flat, tr_off, tr_num = pack(train)
    ev_flat, ev_off, ev_num = pack(ev)
    mean = tr_num.mean(axis=0).astype(np.float32)
    std = tr_num.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    a_true, c_true = labels(train)
    model = _build_model_cls()(int(_DIM), args.hidden, tr_num.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    aw, cw = train_classes(train)
    a_loss = torch.nn.CrossEntropyLoss(weight=aw)
    c_loss = torch.nn.CrossEntropyLoss(weight=cw)
    mean_t = torch.tensor(mean, device=DEVICE)
    std_t = torch.tensor(std, device=DEVICE)
    rng = random.Random(args.seed)
    t0 = time.time()
    history = []
    for ep in range(args.epochs):
        # Weighted oversampling of rare classes via a deterministic row list.
        ids = list(range(len(train)))
        if ep > 0:
            rare = [i for i, (a, c) in enumerate(zip(a_true, c_true))
                    if a != ACTION_LABELS.index("no_call")
                    or c != CAP_LABELS.index("satisfiable")]
            # repeat rare rows so call/missing warnings remain frequent
            extra = max(0, len(train) // 2 - len(rare))
            if extra and rare:
                ids.extend(rng.choices(rare, k=extra))
            rng.shuffle(ids)
        flat = tr_flat; off = tr_off; num = tr_num
        # custom batches over ids
        batches = 0; total = 0.0
        for start in range(0, len(ids), args.batch):
            sel = ids[start:start + args.batch]
            sel_flat, pos, cur = [], [], 0
            for j in sel:
                a0 = int(off[j]); b0 = int(off[j + 1]) if j + 1 < len(off) else len(flat)
                sel_flat.extend(flat[a0:b0]); pos.append(len(sel_flat) - (b0 - a0))
            idx = torch.tensor(sel_flat, dtype=torch.long, device=DEVICE)
            offsets = torch.tensor(pos, dtype=torch.long, device=DEVICE)
            numeric = (torch.tensor(num[sel], dtype=torch.float32, device=DEVICE) - mean_t) / std_t
            at = torch.tensor(a_true[sel], dtype=torch.long, device=DEVICE)
            ct = torch.tensor(c_true[sel], dtype=torch.long, device=DEVICE)
            opt.zero_grad()
            al, cl = model(idx, offsets, numeric)
            loss = a_loss(al, at) + c_loss(cl, ct)
            loss.backward(); opt.step()
            total += float(loss.detach()); batches += 1
        metrics = evaluate(model, ev, ev_flat, ev_off, ev_num, mean, std)
        metrics["epoch"] = ep + 1
        metrics["loss"] = total / max(1, batches)
        history.append(metrics)
        print(json.dumps({"epoch": ep + 1, "loss": metrics["loss"],
                          "eval": {k: round(v, 4) if isinstance(v, float) else v
                                   for k, v in metrics.items()
                                   if k not in ("epoch", "loss")}},
                         ensure_ascii=False), flush=True)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"dim": int(_DIM), "hidden": args.hidden,
                "n_numeric": int(tr_num.shape[1]),
                "state_dict": model.state_dict(), "mean": mean, "std": std,
                "action_labels": ACTION_LABELS, "capability_labels": CAP_LABELS,
                "device": str(DEVICE), "sources": ["open_fc", "open_conversation",
                                                   "open_schema_missing_param"]},
               out)
    report = {"device": str(DEVICE), "cuda_available": bool(torch.cuda.is_available()),
              "train": len(train), "eval": len(ev), "epochs": args.epochs,
              "elapsed_sec": round(time.time() - t0, 2),
              "history": history, "final": history[-1],
              "checkpoint": str(out),
              "train_labels": {f"{a}|{c}": int(((a_true == i) & (c_true == j)).sum())
                               for i, a in enumerate(ACTION_LABELS)
                               for j, c in enumerate(CAP_LABELS)},
              "eval_labels": {f"{a}|{c}": int(((ev_a_true == i) & (ev_c_true == j)).sum())
                              for i, a in enumerate(ACTION_LABELS)
                              for j, c in enumerate(CAP_LABELS)},
              "no_bfcl_episodes": True, "no_bfcl_gold": True}
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps({"device": str(DEVICE), "checkpoint": str(out),
                      "report": args.report, "final": history[-1]}, indent=2))


if __name__ == "__main__":
    main()
