#!/usr/bin/env python3
"""Train the small vision heads that sit on frozen SigLIP2 features.

Two general heads, no benchmark-specific rules:

* ``classifier``: a linear (ridge) or MLP probe over pooled image embeddings.
  Reads an ``.npz`` with ``train_x/train_y`` (plus optional ``test_x/test_y``
  and ``label_names``) as written by ``encode_vision_features.py``.  When the
  ridge penalty is not fixed, it is chosen by cross-validation on the train
  split only.  The result is saved with ``organ.visual_head.save_probe``, the
  format the default vision path loads from ``models/vision_head``.
* ``vqa``: the cross-attention VQA head over frozen question-token and image
  patch states.  Reads a feature directory with ``train.npz`` / ``val.npz`` /
  ``vocab.json`` / ``val_gold.json`` and saves the checkpoint plus answer
  vocabulary with ``organ.visual_vqa_head.save_head`` for the default VQA path.

The encoders stay frozen; only the heads are fitted.  Every reported number is
on the held-out split the caller provides.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# classifier probe
# ---------------------------------------------------------------------------
def _cv_l2(x: np.ndarray, y: np.ndarray, candidates: Sequence[float],
           folds: int = 5, seed: int = 0) -> float:
    """Pick the ridge penalty on the train split only."""
    from organ.visual_head import VisionProbe

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    best_l2, best_acc = float(candidates[0]), -1.0
    for lam in candidates:
        accs = []
        for f in range(folds):
            hold = idx[f::folds]
            rest = np.setdiff1d(idx, hold)
            if len(np.unique(y[rest])) < 2:
                continue
            p = VisionProbe(x.shape[1], int(y.max()) + 1, "linear",
                            l2=float(lam), backend="python").fit(x[rest], y[rest])
            accs.append(float((p.predict(x[hold]).argmax(1) == y[hold]).mean()))
        acc = float(np.mean(accs)) if accs else -1.0
        if acc > best_acc:
            best_l2, best_acc = float(lam), acc
    return best_l2


def train_classifier(features: str, out: str, kind: str = "linear",
                     l2: Optional[float] = None, hidden: int = 256,
                     epochs: int = 30, lr: float = 0.003, seed: int = 0,
                     backend: str = "auto",
                     metrics_path: Optional[str] = None) -> Dict[str, Any]:
    """Fit and save a probe on an encoder-feature ``.npz``."""
    from organ.visual_head import VisionProbe, save_probe, top1, top5

    with np.load(features, allow_pickle=True) as z:
        x_tr = np.asarray(z["train_x"], dtype=np.float32)
        y_tr = np.asarray(z["train_y"], dtype=np.uint32).reshape(-1)
        labels = ([str(v) for v in z["label_names"]]
                  if "label_names" in z.files else [str(i) for i in range(int(y_tr.max()) + 1)])
        x_te = np.asarray(z["test_x"], dtype=np.float32) if "test_x" in z.files else None
        y_te = np.asarray(z["test_y"], dtype=np.uint32).reshape(-1) if "test_y" in z.files else None
    if len(labels) != int(y_tr.max()) + 1:
        raise ValueError("label_names does not match train_y classes")
    if kind == "linear" and l2 is None:
        l2 = _cv_l2(x_tr, y_tr, (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0), seed=seed)
    if l2 is None:
        l2 = 1e-3 if kind == "linear" else 1e-4
    probe = VisionProbe(x_tr.shape[1], len(labels), kind, hidden=hidden, l2=l2,
                        epochs=epochs, lr=lr, seed=seed, backend=backend)
    t0 = time.perf_counter()
    probe.fit(x_tr, y_tr)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_probe(probe, str(out_path), labels)
    metrics: Dict[str, Any] = {
        "task": "vision_classifier",
        "kind": kind,
        "dim": int(x_tr.shape[1]),
        "classes": len(labels),
        "labels": labels,
        "n_train": int(len(y_tr)),
        "l2": float(l2),
        "hidden": int(hidden),
        "epochs": int(epochs),
        "seed": int(seed),
        "backend": probe.backend,
        "params": int(probe.param_len()),
        "size_kb": round(probe.param_len() * 4 / 1024.0, 1),
        "fit_ms": round(fit_ms, 2),
    }
    if x_te is not None and y_te is not None:
        t0 = time.perf_counter()
        probs = probe.predict(x_te)
        predict_ms = (time.perf_counter() - t0) * 1000.0
        metrics.update({
            "n_test": int(len(y_te)),
            "top1": top1(probs, y_te),
            "predict_ms_per_item": round(predict_ms / max(1, len(y_te)), 3),
        })
        if len(labels) > 5:
            metrics["top5"] = top5(probs, y_te)
    mpath = Path(metrics_path) if metrics_path else Path(str(out_path) + ".metrics.json")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=1)
    print(json.dumps(metrics, indent=1))
    return metrics


# ---------------------------------------------------------------------------
# cross-attention VQA head
# ---------------------------------------------------------------------------
def _norm(s: Any) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def vqa_accuracy(pred: Sequence[str], gold_lists: Sequence[Sequence[str]]) -> float:
    """Official VQAv2 average-over-annotators accuracy."""
    scores = []
    for p, golds in zip(pred, gold_lists):
        pn = _norm(p)
        matches = sum(1 for g in (golds or []) if _norm(g) == pn)
        scores.append(min(1.0, matches / 3.0))
    return float(np.mean(scores)) if scores else 0.0


def train_vqa(features_dir: str, out: str, epochs: int = 40,
              batch: int = 64, lr: float = 3e-4, hidden: int = 256,
              heads: int = 4, seed: int = 0, class_balanced: bool = False,
              device: Optional[str] = None, arch: str = "pooled_fusion",
              soft_targets: Optional[str] = None,
              dropout: Optional[float] = None,
              weight_decay: float = 0.01,
              metrics_path: Optional[str] = None) -> Dict[str, Any]:
    """Fit and save a VQA head on cached encoder states.

    ``arch`` selects ``pooled_fusion`` (pooled question/image plus
    question-weighted patches) or ``cross_attention``.  ``soft_targets`` points
    at an ``.npz`` with ``vocab`` and ``soft`` [N, V] to train against the
    full annotator answer distribution instead of one majority label.
    """
    import torch

    from organ.visual_vqa_head import build_vqa_head, save_head

    root = Path(features_dir)
    tr = np.load(root / "train.npz")
    va = np.load(root / "val.npz")
    vocab = json.load(open(root / "vocab.json", encoding="utf-8"))["vocab"]
    val_gold = (json.load(open(root / "val_gold.json", encoding="utf-8"))["answers"]
                if (root / "val_gold.json").is_file() else [])
    soft: Optional[Any] = None
    if soft_targets:
        st = np.load(soft_targets, allow_pickle=True)
        vocab = [str(v) for v in st["vocab"]]
        soft = torch.tensor(st["soft"]).float()
        if soft.shape[0] != len(tr["question"]):
            raise ValueError("soft target rows do not match train questions")

    torch.manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    xq = torch.tensor(tr["question"]).float().to(dev)
    mq = torch.tensor(tr["question_mask"]).bool().to(dev)
    xi = torch.tensor(tr["image"]).float().to(dev)
    mi = torch.ones(xi.shape[:2], dtype=torch.bool, device=dev)
    y = torch.tensor(tr["answer"]).long().to(dev)
    keep = y >= 0
    xq, mq, xi, mi, y = xq[keep], mq[keep], xi[keep], mi[keep], y[keep]
    if soft is not None:
        soft = soft.to(dev)[keep]

    vq = torch.tensor(va["question"]).float().to(dev)
    vmq = torch.tensor(va["question_mask"]).bool().to(dev)
    vi = torch.tensor(va["image"]).float().to(dev)
    vmi = torch.ones(vi.shape[:2], dtype=torch.bool, device=dev)

    dim = int(xi.shape[-1])
    if dropout is None:
        dropout = 0.3 if arch == "pooled_fusion" else 0.1
    head = build_vqa_head(dim, len(vocab), hidden=hidden, heads=heads,
                          arch=arch, dropout=float(dropout)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    if class_balanced and soft is None:
        counts = torch.bincount(y, minlength=len(vocab)).float()
        weights = (counts.sum() / (counts + 1.0)).clamp(max=20.0).to(dev)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    n = int(y.shape[0])
    t0 = time.perf_counter()
    for epoch in range(epochs):
        head.train()
        perm = torch.randperm(n, device=dev)
        total = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            logits = head(xq[idx], mq[idx], xi[idx], mi[idx])
            if soft is not None:
                loss = -(soft[idx] * torch.log_softmax(logits, dim=-1)).sum(1).mean()
            else:
                loss = loss_fn(logits, y[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch + 1} loss {total / max(1, n):.4f}", flush=True)
    fit_s = time.perf_counter() - t0

    head.eval()
    preds: list[int] = []
    with torch.no_grad():
        for start in range(0, vq.shape[0], 128):
            logits = head(vq[start:start + 128], vmq[start:start + 128],
                          vi[start:start + 128], vmi[start:start + 128])
            preds.extend(logits.argmax(dim=1).cpu().tolist())
    pred_answers = [vocab[i] for i in preds]
    meta = {"vocab": vocab, "dim": dim, "hidden": int(hidden),
            "heads": int(heads),
            "arch": arch, "dropout": float(dropout),
            "max_question_tokens": int(vq.shape[1])}
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_head(head, str(out_path), meta=meta)
    metrics: Dict[str, Any] = {
        "task": "vision_vqa",
        "device": dev,
        "train_n": n,
        "val_n": int(vq.shape[0]),
        "answers": len(vocab),
        "arch": arch,
        "dropout": float(dropout),
        "loss": "soft_ce" if soft is not None else "ce",
        "head_params": int(sum(p.numel() for p in head.parameters())),
        "epochs": int(epochs),
        "class_balanced": bool(class_balanced),
        "fit_s": round(fit_s, 2),
    }
    if val_gold:
        metrics["vqa_accuracy"] = round(vqa_accuracy(pred_answers, val_gold), 4)
        metrics["top1_vs_first_gold"] = round(float(np.mean(
            [_norm(p) == _norm(g[0]) for p, g in zip(pred_answers, val_gold)
             if g])), 4)
    mpath = Path(metrics_path) if metrics_path else Path(str(out_path) + ".metrics.json")
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=1)
    print(json.dumps(metrics, indent=1))
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="task", required=True)

    c = sub.add_parser("classifier")
    c.add_argument("--features", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--kind", choices=("linear", "mlp"), default="linear")
    c.add_argument("--l2", type=float, default=None)
    c.add_argument("--hidden", type=int, default=256)
    c.add_argument("--epochs", type=int, default=30)
    c.add_argument("--lr", type=float, default=0.003)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--backend", default="auto")
    c.add_argument("--metrics", default=None)

    v = sub.add_parser("vqa")
    v.add_argument("--features-dir", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--epochs", type=int, default=100)
    v.add_argument("--batch", type=int, default=64)
    v.add_argument("--lr", type=float, default=3e-4)
    v.add_argument("--hidden", type=int, default=1536)
    v.add_argument("--heads", type=int, default=4)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--class-balanced", action="store_true")
    v.add_argument("--arch", choices=("pooled_fusion", "cross_attention"),
                   default="pooled_fusion")
    v.add_argument("--soft-targets", default=None)
    v.add_argument("--dropout", type=float, default=None)
    v.add_argument("--weight-decay", type=float, default=0.01)
    v.add_argument("--device", default=None)
    v.add_argument("--metrics", default=None)

    args = ap.parse_args()
    if args.task == "classifier":
        train_classifier(args.features, args.out, kind=args.kind, l2=args.l2,
                         hidden=args.hidden, epochs=args.epochs, lr=args.lr,
                         seed=args.seed, backend=args.backend,
                         metrics_path=args.metrics)
    else:
        train_vqa(args.features_dir, args.out, epochs=args.epochs,
                  batch=args.batch, lr=args.lr, hidden=args.hidden,
                  heads=args.heads, seed=args.seed,
                  class_balanced=args.class_balanced, device=args.device,
                  arch=args.arch, soft_targets=args.soft_targets,
                  dropout=args.dropout, weight_decay=args.weight_decay,
                  metrics_path=args.metrics)


if __name__ == "__main__":
    main()
