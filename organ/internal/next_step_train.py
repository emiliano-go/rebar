"""The next-step ranker as a torch module, for training only (serving uses next_step.Ranker).

Same encoder, heads and checkpoint layout as organ/internal/next_step.py. Imports torch here,
and nothing on a serving path imports this module.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from organ.internal.next_step import ENCODER, HEADS, MAX_LEN, MODEL_DIR


class Ranker(nn.Module):
    """One shared encoder, three heads."""

    def __init__(self) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        width = self.encoder.config.hidden_size
        self.heads = nn.ModuleDict({h: nn.Linear(width, 1) for h in HEADS})

    def forward(self, state: str, candidates: list[str], head: str) -> torch.Tensor:
        return self.score_pairs([state] * len(candidates), candidates, head)

    def score_pairs(self, states: list[str], candidates: list[str], head: str) -> torch.Tensor:
        device = next(self.heads.parameters()).device
        batch = self.tokenizer(states, candidates, truncation="only_first", max_length=MAX_LEN,
                               padding=True, return_tensors="pt").to(device)
        hidden = self.encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1)
        return self.heads[head](pooled).squeeze(-1)


def load(device: str = "cpu", path: Path | None = None) -> Ranker:
    """Load trained torch weights. A missing file is an error: there is no untrained fallback."""
    weights = (path or MODEL_DIR) / "ranker.pt"
    model = Ranker()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()
