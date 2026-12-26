#!/usr/bin/env python3
"""Train the web candidate selector with outcome reward (RL).

The candidate pools and labels come from open teacher trajectories, never
from BFCL.  Default optimization is a one-step outcome-reward policy
gradient; a small supervised warm-start is optional and off by default.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]

from organ.web_candidate_selector import (  # noqa: E402
    CandidateSelector,
    FEATURE_NAMES,
    save_selector,
)


def load_examples(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pick_split(rows: List[Dict[str, Any]], val_every: int
               ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train, val = [], []
    for r in rows:
        idx = int(r.get("index") or 0)
        (val if val_every and idx % val_every == 0 else train).append(r)
    return train, val


def usable(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows
            if r.get("oracle_candidate")
            and any(int(c.get("label") or 0) for c in r["candidates"])]


def baselines(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    n = max(len(rows), 1)
    top_hw = top_qa = qa_sel = 0
    for r in rows:
        cs = r.get("candidates") or []
        if cs:
            if max(cs, key=lambda c: float(c.get("score") or 0.0)).get("label"):
                top_hw += 1
            if max(cs, key=lambda c: float(c.get("qa_score") or 0.0)).get("label"):
                top_qa += 1
        if r.get("qa_correct"):
            qa_sel += 1
    return {"top_hw": top_hw / n, "top_qa": top_qa / n,
            "qa_selected": qa_sel / n}


def prep(r: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    feats = torch.tensor(
        [c["features"] for c in r["candidates"]], dtype=torch.float32)
    labels = torch.tensor(
        [int(c.get("label") or 0) for c in r["candidates"]],
        dtype=torch.float32)
    return feats, labels


def choose(logits: torch.Tensor, labels: torch.Tensor) -> int:
    return int(torch.argmax(logits).item())


def accuracy(model: CandidateSelector, rows: List[Dict[str, Any]]
             ) -> float:
    if not rows:
        return 0.0
    model.eval()
    ok = 0
    with torch.no_grad():
        for r in rows:
            feats, labels = prep(r)
            logits = model(feats)
            ok += int(labels[choose(logits, labels)].item())
    return ok / len(rows)


def supervised_loss(logits: torch.Tensor, labels: torch.Tensor
                    ) -> torch.Tensor:
    pos = labels / labels.sum()
    logp = torch.log_softmax(logits, dim=0)
    return -(pos * logp).sum()


def expected_reward_loss(logits: torch.Tensor, labels: torch.Tensor
                         ) -> torch.Tensor:
    """One-step policy gradient for E[reward] with an exact baseline."""
    p = torch.softmax(logits, dim=0)
    r = labels
    expected = (p * r).sum()
    logp = torch.log_softmax(logits, dim=0)
    # detach p: this is grad E[r] under the current policy.
    return -((p.detach() * (r - expected.detach()) * logp).sum())


def sampled_reinforce_loss(logits: torch.Tensor, labels: torch.Tensor,
                           baseline: float) -> torch.Tensor:
    p = torch.softmax(logits, dim=0)
    action = int(torch.multinomial(p, 1).item())
    logp = torch.log_softmax(logits, dim=0)
    reward = float(labels[action].item())
    return -logp[action] * (reward - baseline)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data", default="bench/web_rerun/selector_train_fetch.jsonl")
    ap.add_argument("--out",
                    default="models/web_selector/web_candidate_selector.pt")
    ap.add_argument("--metrics",
                    default="bench/web_rerun/selector_train_metrics.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmstart-epochs", type=int, default=0)
    ap.add_argument("--algo", choices=("expected", "reinforce"),
                    default="expected")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-pos", type=int, default=1)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    all_rows = load_examples(args.data)
    rows = usable(all_rows)
    train, val = pick_split(rows, args.val_every)
    print("loaded=%d usable=%d train=%d val=%d oracle_rate=%.1f%%"
          % (len(all_rows), len(rows), len(train), len(val),
             100.0 * len(rows) / max(len(all_rows), 1)), flush=True)
    print("baselines", baselines(rows), "val", baselines(val), flush=True)
    model = CandidateSelector(len(FEATURE_NAMES), args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_state = None
    best_acc = -1.0
    history = []
    for epoch in range(args.epochs):
        random.shuffle(train)
        model.train()
        total = 0.0
        for r in train:
            feats, labels = prep(r)
            logits = model(feats)
            if epoch < args.warmstart_epochs:
                loss = supervised_loss(logits, labels)
            elif args.algo == "reinforce":
                loss = sampled_reinforce_loss(logits, labels, 0.0)
            else:
                loss = expected_reward_loss(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
        train_acc = accuracy(model, train)
        val_acc = accuracy(model, val)
        history.append({"epoch": epoch, "loss": total / max(len(train), 1),
                        "train_acc": train_acc, "val_acc": val_acc})
        print("epoch=%d loss=%.4f train_acc=%.3f val_acc=%.3f"
              % (epoch, total / max(len(train), 1), train_acc, val_acc),
              flush=True)
        if val and val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        elif not val and train_acc > best_acc:
            best_acc = train_acc
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    save_selector(model, args.out)
    metrics = {
        "loaded": len(all_rows),
        "usable": len(rows),
        "oracle_rate": len(rows) / max(len(all_rows), 1),
        "train": len(train),
        "val": len(val),
        "baselines": baselines(rows),
        "val_baselines": baselines(val),
        "train_acc": accuracy(model, train),
        "val_acc": accuracy(model, val),
        "history": history,
        "feature_names": list(FEATURE_NAMES),
        "algo": args.algo,
        "warmstart_epochs": args.warmstart_epochs,
    }
    with open(args.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print("WROTE %s val_acc=%.3f metrics=%s"
          % (args.out, metrics["val_acc"], args.metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
