"""Linear and MLP probes over frozen visual embeddings.

The visual organ's encoder is frozen; a probe is the cheap head that asks how
much class information the embedding already carries. The linear probe is a
closed-form ridge classifier (no iterative training, no benchmark labels in
the encoder), and the MLP probe is a small torch head trained on the same
frozen features. Both are reported beside the zero-shot number, never
instead of it.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-8)


class LinearProbe:
    """Closed-form ridge classifier on frozen embeddings."""

    def __init__(self, ridge: float = 1.0):
        self.ridge = ridge
        self.classes: List[str] = []
        self.w: Optional[np.ndarray] = None

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[str]) -> "LinearProbe":
        xa = _l2(np.asarray(x, dtype=np.float64))
        self.classes = sorted(set(y))
        idx = {c: i for i, c in enumerate(self.classes)}
        ya = np.zeros((len(y), len(self.classes)), dtype=np.float64)
        for i, label in enumerate(y):
            ya[i, idx[label]] = 1.0
        d = xa.shape[1]
        a = xa.T @ xa + self.ridge * np.eye(d)
        self.w = np.linalg.solve(a, xa.T @ ya)
        return self

    def predict(self, x: Sequence[Sequence[float]]) -> List[str]:
        xa = _l2(np.asarray(x, dtype=np.float64))
        logits = xa @ self.w
        return [self.classes[i] for i in logits.argmax(axis=1)]

    def score(self, x: Sequence[Sequence[float]], y: Sequence[str]) -> float:
        pred = self.predict(x)
        return sum(1 for a, b in zip(pred, y) if a == b) / max(1, len(y))


class MlpProbe:
    """One-hidden-layer torch probe, trained on frozen embeddings."""

    def __init__(self, hidden: int = 256, epochs: int = 60, lr: float = 1e-3):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.classes: List[str] = []
        self.net = None

    def fit(self, x: Sequence[Sequence[float]], y: Sequence[str]) -> "MlpProbe":
        import torch
        from torch import nn

        torch.manual_seed(0)
        xa = _l2(np.asarray(x, dtype=np.float32))
        self.classes = sorted(set(y))
        idx = {c: i for i, c in enumerate(self.classes)}
        ya = torch.tensor([idx[v] for v in y], dtype=torch.long)
        xt = torch.tensor(xa)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = nn.Sequential(
            nn.Linear(xa.shape[1], self.hidden), nn.GELU(),
            nn.Dropout(0.1), nn.Linear(self.hidden, len(self.classes)),
        ).to(device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=0.01)
        loss_fn = nn.CrossEntropyLoss()
        xt, ya = xt.to(device), ya.to(device)
        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(self.net(xt), ya)
            loss.backward()
            opt.step()
        return self

    def predict(self, x: Sequence[Sequence[float]]) -> List[str]:
        import torch

        xa = torch.tensor(_l2(np.asarray(x, dtype=np.float32)))
        device = next(self.net.parameters()).device
        self.net.eval()
        with torch.no_grad():
            out = self.net(xa.to(device)).argmax(dim=1).cpu().tolist()
        return [self.classes[i] for i in out]

    def score(self, x: Sequence[Sequence[float]], y: Sequence[str]) -> float:
        pred = self.predict(x)
        return sum(1 for a, b in zip(pred, y) if a == b) / max(1, len(y))
