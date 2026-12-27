"""Small query-domain router NN used by the composed planner."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

ROUTER_CLASSES = ["general", "filesystem", "trading", "messaging", "travel"]


@dataclass
class TurnRouterConfig:
    encoder_path: str = ".cache/modernbert-base"
    max_length: int = 256
    hidden: int = 768
    num_classes: int = len(ROUTER_CLASSES)
    dropout: float = 0.1
    tokenizer: Any = field(default=None, repr=False)


class TurnRouter(nn.Module):
    def __init__(self, cfg: TurnRouterConfig | None = None):
        super().__init__()
        self.cfg = cfg or TurnRouterConfig()
        if self.cfg.tokenizer is None:
            self.cfg.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.encoder_path)
        self.tokenizer = self.cfg.tokenizer
        self.encoder = AutoModel.from_pretrained(self.cfg.encoder_path)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.head = nn.Sequential(
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden, self.cfg.hidden),
            nn.GELU(),
            nn.Linear(self.cfg.hidden, self.cfg.num_classes),
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, texts: List[str], device=None):
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=self.cfg.max_length,
                             return_tensors="pt")
        device = device or next(self.head.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return pooled

    def logits(self, texts, device=None):
        return self.head(self.encode(texts, device=device))

    def route(self, text, device=None):
        z = self.logits([str(text or "")], device=device)
        probs = torch.softmax(z.detach(), -1)[0]
        idx = int(torch.argmax(probs).item())
        return ROUTER_CLASSES[idx], float(probs[idx]), {
            k: float(probs[i]) for i, k in enumerate(ROUTER_CLASSES)}
