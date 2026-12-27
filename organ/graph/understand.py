"""Input head: any phrasing -> a typed request (tool, action, values copied from the words).

The tools are not fixed classes: each (action, tool) is described in words from the registry and
the model ranks descriptions against the request, so a new tool needs no retraining. Values are
spans of the request picked by a start/end head; code never invents one.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

ENCODER = "intfloat/e5-small-v2"
MODEL = Path(__file__).resolve().parents[2] / "models" / "understand" / "input.pt"
NONE = "none"
MAX_LEN = 160
UNSURE = 0.6  # below this the head asks instead of acting
_VERBS = {"create": "add or save", "edit": "change or correct", "delete": "remove",
          "query": "look up or list", "total": "add up or count"}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fields: dict[str, str]   # field -> type
    actions: tuple[str, ...]


@dataclass
class Request:
    tool: str
    action: str
    values: dict[str, str] = field(default_factory=dict)
    sure: float = 0.0

    @property
    def ask(self) -> bool:
        return self.tool != NONE and self.sure < UNSURE


def from_registry(tools: Sequence[dict[str, Any]]) -> list[Tool]:
    out = []
    for t in tools:
        actions = tuple(t.get("actions") or ())
        fields = {k: str(v) for k, v in (t.get("fields") or {}).items()}
        if "money" in fields.values() or "number" in fields.values():
            actions += ("total",)
        out.append(Tool(t["name"], t.get("description") or "", fields, actions))
    return out


def option_text(tool: Tool | None, action: str = "") -> str:
    if tool is None:
        return "nothing to do with the saved records: chat, a general question, or something else"
    return f"{_VERBS.get(action, action)} in {tool.name}: {tool.description}"


def slot_text(tool_name: str, name: str, kind: str) -> str:
    return f"which words give the {name.replace('_', ' ')} ({kind.split('@')[0]}) for {tool_name}?"


class InputModel(nn.Module):
    """One shared encoder; a match head for options and a span head for values."""

    def __init__(self, loops: int = 1) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        width = self.encoder.config.hidden_size
        self.match = nn.Linear(width, 1)
        self.span = nn.Linear(width, 2)
        # Loops after Dory 2.0: the last layers run again, each pass moving the state by a
        # gated step that starts at zero, so training begins as the unlooped model.
        self.loops = loops
        if loops > 1:
            self.gate = nn.Linear(width, width)
            self.step = nn.Parameter(torch.zeros(loops - 1, width))

    def encode(self, enc) -> torch.Tensor:
        hidden = self.encoder(**enc).last_hidden_state
        if self.loops > 1:
            mask = (1.0 - enc["attention_mask"][:, None, None, :].to(hidden.dtype))
            mask = mask * torch.finfo(hidden.dtype).min
            for k in range(self.loops - 1):
                state = hidden
                for layer in self.encoder.encoder.layer[-2:]:
                    out = layer(state, attention_mask=mask)
                    state = out[0] if isinstance(out, tuple) else out
                hidden = hidden + torch.sigmoid(self.gate(hidden)) * self.step[k] * (state - hidden)
        return hidden

    def batch(self, first: list[str], second: list[str], offsets: bool = False):
        device = self.match.weight.device
        enc = self.tokenizer(first, second, truncation=True, max_length=MAX_LEN, padding=True,
                             return_tensors="pt", return_offsets_mapping=offsets)
        spans = enc.pop("offset_mapping") if offsets else None
        sides = [enc.sequence_ids(i) for i in range(len(first))] if offsets else None
        return enc.to(device), spans, sides

    def scores(self, requests: list[str], options: list[str]) -> torch.Tensor:
        enc, _, _ = self.batch(requests, options)
        hidden = self.encode(enc)
        mask = enc["attention_mask"].unsqueeze(-1)
        return self.match((hidden * mask).sum(1) / mask.sum(1)).squeeze(-1)

    def spans(self, questions: list[str], requests: list[str]):
        """start/end logits, only over the request's tokens and position 0 ("not said")."""
        enc, offsets, sides = self.batch(questions, requests, offsets=True)
        logits = self.span(self.encode(enc))
        allowed = torch.tensor([[s == 1 for s in row] for row in sides], device=logits.device)
        allowed[:, 0] = True
        logits = logits.masked_fill(~allowed.unsqueeze(-1), -1e4)
        return logits[..., 0], logits[..., 1], offsets, sides


def path_for(loops: int) -> Path:
    return MODEL if loops == 1 else MODEL.with_name(f"input_loop{loops}.pt")


def load(device: str = "cpu", loops: int = 1) -> InputModel:
    model = InputModel(loops)
    model.load_state_dict(torch.load(path_for(loops), map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.inference_mode()
def understand(model: InputModel, text: str, tools: Sequence[Tool]) -> Request:
    options = [(None, "")] + [(t, a) for t in tools for a in t.actions]
    probs = model.scores([text] * len(options),
                         [option_text(t, a) for t, a in options]).softmax(0)
    best = int(probs.argmax())
    tool, action = options[best]
    if tool is None:
        return Request(NONE, "", sure=float(probs[best]))
    out = Request(tool.name, action, sure=float(probs[best]))
    names = list(tool.fields)
    if names:
        start, end, offsets, _ = model.spans(
            [slot_text(tool.name, n, tool.fields[n]) for n in names], [text] * len(names))
        for i, name in enumerate(names):
            a = int(start[i].argmax())
            if a == 0:
                continue
            b = a + int(end[i][a:a + 12].argmax())
            out.values[name] = text[int(offsets[i][a][0]):int(offsets[i][b][1])]
    return out
