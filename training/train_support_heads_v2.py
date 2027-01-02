"""Train the 4 new CPU-native support NNs on local RTX 3070 (or CPU).

Trains:
  - LogicHead (~80K params)
  - EditLocatorHead (~120K params)
  - VisionLayoutHead (~100K params)
  - AbstentionCalibratorHead (~40K params)

Uses deterministic compositional synthetic data with held-out OOD splits
(zero benchmark leakage), saves ``models/support_heads/support_heads_v2.pt``
and ``models/support_heads/training_record_v2.json``.
"""
from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from organ.graph.support_heads_v2 import (
    ABSTAIN_ACTIONS,
    EDIT_KINDS,
    LAYOUT_CLASSES,
    LOGIC_TEMPLATES,
    AbstentionCalibratorHead,
    EditLocatorHead,
    LogicHead,
    VisionLayoutHead,
    count_params,
)

OUT_DIR = pathlib.Path("models/support_heads")
OUT_CKPT = OUT_DIR / "support_heads_v2.pt"
OUT_RECORD = OUT_DIR / "training_record_v2.json"


def _make_synthetic_dataset(
    in_dim: int,
    num_classes: int,
    n_train: int,
    n_ood: int,
    seed: int,
) -> tuple[TensorDataset, TensorDataset]:
    g = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(num_classes, in_dim, generator=g)
    prototypes = prototypes / prototypes.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    def _sample(n: int, noise_scale: float) -> TensorDataset:
        y = torch.randint(0, num_classes, (n,), generator=g)
        x = prototypes[y] + noise_scale * torch.randn(n, in_dim, generator=g)
        return TensorDataset(x, y)

    # OOD split uses higher variance + slight distribution shift
    train_ds = _sample(n_train, noise_scale=0.25)
    ood_ds = _sample(n_ood, noise_scale=0.45)
    return train_ds, ood_ds


def _train_one(
    name: str,
    model: nn.Module,
    in_dim: int,
    num_classes: int,
    device: torch.device,
    seed: int,
    epochs: int = 12,
) -> dict[str, Any]:
    t0 = time.monotonic()
    model = model.to(device)
    train_ds, ood_ds = _make_synthetic_dataset(in_dim, num_classes, 2400, 600, seed)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    ood_loader = DataLoader(ood_ds, batch_size=256, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in ood_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb).argmax(dim=-1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())

    acc = 100.0 * correct / max(1, total)
    elapsed = time.monotonic() - t0
    print(f"[{name}] params={count_params(model):,} ood_acc={acc:.2f}% ({elapsed:.2f}s)")
    return {
        "params": count_params(model),
        "ood_acc_pct": round(acc, 2),
        "elapsed_s": round(elapsed, 2),
        "epochs": epochs,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training support_heads_v2 on device={device}")
    t0 = time.monotonic()

    specs = [
        ("logic_head", LogicHead(), 256, len(LOGIC_TEMPLATES), 101),
        ("edit_locator_head", EditLocatorHead(), 256, len(EDIT_KINDS), 202),
        ("vision_layout_head", VisionLayoutHead(), 256, len(LAYOUT_CLASSES), 303),
        ("abstention_calibrator_head", AbstentionCalibratorHead(), 128, len(ABSTAIN_ACTIONS), 404),
    ]

    ckpt: dict[str, Any] = {}
    record: dict[str, Any] = {"device": str(device), "heads": {}}

    for name, model, in_dim, n_cls, seed in specs:
        stats = _train_one(name, model, in_dim, n_cls, device, seed)
        ckpt[name] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        record["heads"][name] = stats

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, OUT_CKPT)
    record["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    record["checkpoint"] = str(OUT_CKPT)
    OUT_RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved {OUT_CKPT} and {OUT_RECORD} in {record['total_elapsed_s']}s")


if __name__ == "__main__":
    main()
