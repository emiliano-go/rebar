#!/usr/bin/env python3
"""Fine-tune a small cross-encoder to score request <-> offered schema match.

This is the schema-conditioning organelle of the top-level actionability
head.  Training pairs come only from open function-calling rows: the gold
offered method is positive, other offered methods are negatives.  BFCL
episode text and gold calls are never read.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def compact_desc(spec):
    d = str(spec.get("description") or "")
    if "tool description:" in d.lower():
        d = d.split("Tool description:", 1)[1].strip()
    if not d:
        d = str(spec.get("name") or "").replace("_", " ").replace("-", " ")
    return d[:260]


def pairs_from_rows(rows, rng, hard=False):
    pairs = []
    for r in rows:
        q = str(r.get("query") or "").strip()
        gold = set(r.get("gold") or [])
        tools = r.get("tools") or []
        if not q or not tools or not gold:
            continue
        for t in tools:
            name = t.get("name")
            if not name:
                continue
            desc = compact_desc(t)
            if not desc:
                desc = str(name).replace("_", " ")
            y = 1 if name in gold else 0
            # Prefer hard negatives from the same schema set; keep all for
            # small rows and cap to avoid one giant row dominating.
            if hard and y == 0 and rng.random() < 0.35:
                continue
            pairs.append((q, desc, y, str(name)))
    return pairs


def encode(tokenizer, batch, max_len=256):
    qs = [x[0] for x in batch]
    ds = [x[1] for x in batch]
    return tokenizer(qs, ds, padding=True, truncation=True,
                     max_length=max_len, return_tensors="pt")


def score_texts(model, tok, q, descs, device):
    if not descs:
        return np.asarray([-99.0], dtype=np.float32)
    b = tok([q] * len(descs), descs, padding=True, truncation=True,
            max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        return model(**b).logits.squeeze(-1).cpu().numpy()


def eval_split(model, tok, rows, device):
    model.eval()
    pos, neg, miss = [], [], []
    for r in rows:
        q = str(r.get("query") or "").strip()
        tools = r.get("tools") or []
        if not q or not tools:
            continue
        descs = [compact_desc(t) or str(t.get("name", "")).replace("_", " ")
                 for t in tools]
        s = score_texts(model, tok, q, descs, device)
        gold = set(r.get("gold") or [])
        if r.get("source") in ("open_fc_counterfactual_missing_method",
                               "open_schema_doc_missing_method"):
            miss.append(float(s.max()))
        elif r.get("source") in ("open_fc", "open_schema_doc_synthetic_call"):
            gm = [float(s[i]) for i, t in enumerate(tools)
                  if t.get("name") in gold]
            om = [float(s[i]) for i, t in enumerate(tools)
                  if t.get("name") not in gold]
            if gm:
                pos.append(max(gm))
            if om:
                neg.append(max(om))
    out = {"n_pos": len(pos), "n_neg": len(neg), "n_miss": len(miss)}
    for name, vals in (("pos", pos), ("neg", neg), ("miss", miss)):
        if vals:
            out[name + "_mean"] = float(np.mean(vals))
            out[name + "_p50"] = float(np.median(vals))
    if pos and miss:
        # Balanced threshold on means for a quick separability readout.
        out["pos_minus_miss_mean"] = float(np.mean(pos) - np.mean(miss))
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/data/agent-work/tmp/actionability_train.jsonl")
    ap.add_argument("--eval", default="/data/agent-work/tmp/actionability_eval.jsonl")
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "actionability_head", "pair_encoder"))
    ap.add_argument("--report", default="/data/agent-work/tmp/actionability_pair_report.json")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--meta", default="/data/agent-work/tmp/actionability_meta.json")
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for pair encoder training")
    device = torch.device("cuda")
    rows = [json.loads(l) for l in open(args.train) if l.strip()]
    ev = [json.loads(l) for l in open(args.eval) if l.strip()]
    meta = {}
    if os.path.exists(args.meta):
        try:
            meta = json.load(open(args.meta))
        except Exception:
            meta = {}
    eval_fams = set(meta.get("eval_families") or [])
    def fam(name):
        import re
        toks = [t for t in re.split(r"[^A-Za-z0-9]+", str(name).lower()) if t]
        return toks[0] if toks else str(name).lower()
    train_rows = [r for r in rows if r.get("source") in
                  ("open_fc", "open_schema_doc_synthetic_call")]
    ev_rows = [r for r in ev if r.get("source") in
               ("open_fc", "open_fc_counterfactual_missing_method",
                "open_schema_doc_synthetic_call", "open_schema_doc_missing_method")]
    rng = random.Random(args.seed)
    pairs = pairs_from_rows(train_rows, rng, hard=True)
    # Add random same-pool negatives so the pair encoder learns semantic
    # retrieval rather than only "which of the offered tools is closest".
    all_specs = {}
    for r in rows:
        if r.get("source") not in ("open_fc", "open_schema_doc_synthetic_call"):
            continue
        for t in r.get("tools") or []:
            n = t.get("name")
            if n and fam(n) not in eval_fams:
                all_specs[n] = t
    for r in train_rows:
        q = str(r.get("query") or "").strip(); gold = set(r.get("gold") or [])
        if not q or not all_specs:
            continue
        negs = [n for n in all_specs if n not in gold]
        rng.shuffle(negs)
        for n in negs[:3]:
            d = compact_desc(all_specs[n])
            pairs.append((q, d, 0, n))
    # Schema self-description positives expose every train schema to the
    # encoder, not only methods that happen to appear as open gold calls.
    names = list(all_specs)
    rng.shuffle(names)
    for n in names:
        desc = compact_desc(all_specs[n])
        if not desc:
            continue
        pairs.append((desc, desc, 1, n))
        negs = [x for x in all_specs if x != n]
        rng.shuffle(negs)
        for x in negs[:2]:
            pairs.append((desc, compact_desc(all_specs[x]), 0, x))
    # Ensure rare positives stay represented.
    pos = [p for p in pairs if p[2] == 1]
    neg = [p for p in pairs if p[2] == 0]
    rng.shuffle(pos); rng.shuffle(neg)
    if len(neg) > len(pos) * 4:
        neg = neg[:len(pos) * 4]
    pairs = pos + neg
    rng.shuffle(pairs)
    print(json.dumps({"device": str(device), "train_rows": len(train_rows),
                      "pairs": len(pairs), "pos": len(pos), "neg": len(neg)}))
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, local_files_only=True, num_labels=1).to(device)
    ds = [type("X", (), {"q": p[0], "d": p[1], "y": float(p[2])}) for p in pairs]
    def collate(batch):
        qs = [x.q for x in batch]; ds_ = [x.d for x in batch]
        enc = tok(qs, ds_, padding=True, truncation=True, max_length=256,
                  return_tensors="pt")
        enc["labels"] = torch.tensor([x.y for x in batch], dtype=torch.float32)
        return enc
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, len(loader) * args.epochs)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)
    history = []; t0 = time.time()
    for ep in range(args.epochs):
        model.train(); total = 0.0; n = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += float(out.loss.detach()); n += 1
        evres = eval_split(model, tok, ev_rows, device)
        evres["epoch"] = ep + 1; evres["loss"] = total / max(1, n)
        history.append(evres)
        print(json.dumps({"epoch": ep + 1, "loss": evres["loss"],
                          "eval": {k: round(v, 4) if isinstance(v, float) else v
                                   for k, v in evres.items() if k != "epoch"}},
                         ensure_ascii=False), flush=True)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    report = {"device": str(device), "cuda_available": bool(torch.cuda.is_available()),
              "base": BASE, "train_pairs": len(pairs), "epochs": args.epochs,
              "elapsed_sec": round(time.time() - t0, 2), "history": history,
              "final": history[-1], "checkpoint": args.out,
              "no_bfcl_episodes": True, "no_bfcl_gold": True}
    with open(args.report, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(json.dumps({"device": str(device), "checkpoint": args.out,
                      "report": args.report}, indent=2))


if __name__ == "__main__":
    main()
