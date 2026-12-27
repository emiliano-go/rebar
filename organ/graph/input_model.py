"""The input head in torch: the form it is trained in. Serving uses model/input_rust.py."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from organ.graph.understand import ENCODER, MAX_LEN, MODEL



class InputModel(nn.Module):
    """One shared encoder; a match head for options and a span head for values."""

    def __init__(self, loops: int = 1, rank: int = 0) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        width = self.encoder.config.hidden_size
        self.match = nn.Linear(width, 1)
        self.span = nn.Linear(width, 2)
        # Loops after Dory 2.0: the last layers run again, each pass moving the state by a
        # gated step. rank > 0 is the relaxed loop: every pass has its own small adapter, so the
        # shared layers may act a little differently each time. It starts with a real step and
        # is graded after every pass; a step starting at zero barely moved (0.09 after training).
        self.loops, self.rank = loops, rank
        if loops > 1:
            self.gate = nn.Linear(width, width)
            self.step = nn.Parameter(torch.full((loops - 1, width), 0.5 if rank else 0.0))
            if rank:
                self.down = nn.Parameter(torch.randn(loops - 1, width, rank) / width ** 0.5)
                self.up = nn.Parameter(torch.zeros(loops - 1, rank, width))

    def passes(self, enc) -> list[torch.Tensor]:
        """The hidden state after each pass, the unlooped one first."""
        hidden = self.encoder(**enc).last_hidden_state
        out = [hidden]
        if self.loops > 1:
            mask = (1.0 - enc["attention_mask"][:, None, None, :].to(hidden.dtype))
            mask = mask * torch.finfo(hidden.dtype).min
            for k in range(self.loops - 1):
                state = hidden
                for layer in self.encoder.encoder.layer[-2:]:
                    made = layer(state, attention_mask=mask)
                    state = made[0] if isinstance(made, tuple) else made
                delta = state - hidden
                if self.rank:
                    delta = delta + (state @ self.down[k]) @ self.up[k]
                hidden = hidden + torch.sigmoid(self.gate(hidden)) * self.step[k] * delta
                out.append(hidden)
        return out

    def encode(self, enc) -> torch.Tensor:
        return self.passes(enc)[-1]

    def batch(self, first: list[str], second: list[str], offsets: bool = False):
        device = next(self.encoder.parameters()).device  # quantized layers have none
        enc = self.tokenizer(first, second, truncation=True, max_length=MAX_LEN, padding=True,
                             return_tensors="pt", return_offsets_mapping=offsets)
        spans = enc.pop("offset_mapping") if offsets else None
        sides = [enc.sequence_ids(i) for i in range(len(first))] if offsets else None
        return enc.to(device), spans, sides

    def pooled(self, hidden: torch.Tensor, enc) -> torch.Tensor:
        mask = enc["attention_mask"].unsqueeze(-1)
        return self.match((hidden * mask).sum(1) / mask.sum(1)).squeeze(-1)

    def bounds(self, hidden: torch.Tensor, sides) -> tuple[torch.Tensor, torch.Tensor]:
        """start/end logits, only over the request's tokens and position 0 ("not said")."""
        logits = self.span(hidden)
        allowed = torch.tensor([[s == 1 for s in row] for row in sides], device=logits.device)
        allowed[:, 0] = True
        logits = logits.masked_fill(~allowed.unsqueeze(-1), -1e4)
        return logits[..., 0], logits[..., 1]

    def scores(self, requests: list[str], options: list[str]) -> torch.Tensor:
        enc, _, _ = self.batch(requests, options)
        return self.pooled(self.encode(enc), enc)

    def spans(self, questions: list[str], requests: list[str]):
        enc, offsets, sides = self.batch(questions, requests, offsets=True)
        start, end = self.bounds(self.encode(enc), sides)
        return start, end, offsets, sides


def path_for(loops: int) -> Path:
    return MODEL if loops == 1 else MODEL.with_name(f"input_loop{loops}.pt")


def load(device: str = "cpu", loops: int = 1) -> InputModel:
    return from_file(path_for(loops), device)


def from_file(path: Path, device: str = "cpu") -> InputModel:
    """A saved head, with as many passes and as large an adapter as it was trained with."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    loops = state["step"].shape[0] + 1 if "step" in state else 1
    model = InputModel(loops, state["up"].shape[1] if "up" in state else 0)
    model.load_state_dict(state)
    return model.to(device).eval()
