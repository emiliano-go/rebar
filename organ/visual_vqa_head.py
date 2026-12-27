"""A small cross-attention VQA head over frozen encoder states.

The encoder is not fine-tuned. The head attends from the question's token
states to the image's patch states, pools the attended question, and predicts
one answer from a fixed vocabulary. It is deliberately small - a few hundred
thousand parameters - so it can be trained on a sample and measured against a
trivial baseline without pretending to be a generative model.

The answer vocabulary and the training split are supplied by the caller; the
head itself knows nothing about any benchmark's answers.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

try:
    import torch
    from torch import nn
    _TORCH = True
except Exception:  # the organ must import without torch
    torch = None  # type: ignore
    nn = None  # type: ignore
    _TORCH = False


if _TORCH:

    class CrossAttentionVqaHead(nn.Module):
        """Question tokens attend to image patch tokens, then classify."""

        def __init__(self, dim: int, n_answers: int, hidden: int = 256,
                     heads: int = 4, dropout: float = 0.1):
            super().__init__()
            self.q_proj = nn.Linear(dim, hidden)
            self.k_proj = nn.Linear(dim, hidden)
            self.v_proj = nn.Linear(dim, hidden)
            self.attn = nn.MultiheadAttention(hidden, heads,
                                             dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(hidden)
            self.drop = nn.Dropout(dropout)
            self.cls = nn.Sequential(
                nn.Linear(hidden, hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, n_answers))

        def forward(self, question, question_mask, image, image_mask):
            """question [B,M,D], image [B,N,D]; masks are True for real tokens."""
            q = self.q_proj(question)
            k = self.k_proj(image)
            v = self.v_proj(image)
            attended, _w = self.attn(
                q, k, v, key_padding_mask=~(image_mask.bool()),
                need_weights=False)
            x = self.norm(q + attended)
            mask = question_mask.unsqueeze(-1).float()
            pooled = (x * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            return self.cls(self.drop(pooled))

else:

    class CrossAttentionVqaHead:  # type: ignore[no-redef]
        def __init__(self, *_args: Any, **_kwargs: Any):
            raise RuntimeError("CrossAttentionVqaHead requires torch")


def build_vqa_head(dim: int, n_answers: int, hidden: int = 256,
                   heads: int = 4) -> "CrossAttentionVqaHead":
    return CrossAttentionVqaHead(dim=dim, n_answers=n_answers,
                                 hidden=hidden, heads=heads)


def save_head(head: "CrossAttentionVqaHead", path: str,
              meta: Optional[Dict[str, Any]] = None) -> None:
    import json

    torch.save({"state_dict": head.state_dict(), "meta": meta or {}}, path)
    if meta is not None:
        with open(path + ".json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)


def load_head(path: str, dim: int, n_answers: int,
              hidden: int = 256, heads: int = 4) -> "CrossAttentionVqaHead":
    head = CrossAttentionVqaHead(dim=dim, n_answers=n_answers,
                                 hidden=hidden, heads=heads)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    head.load_state_dict(blob["state_dict"])
    head.eval()
    return head
