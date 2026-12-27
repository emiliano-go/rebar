"""Shared pieces for the reasoner's two token heads: encoder, batching, value parsing, spans.

Both heads sit on intfloat/e5-small-v2 (loaded from the local HF cache) and tag words, not
subwords: each word is represented by its first subtoken.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from model.reasoner_text import (CUES, EXTRACT_TAGS, FIRST_PERSON_WORDS, MONTH_INDEX,  # noqa: F401
                                 PLAN_TAGS, USER_ENTITY, VALUE_TYPES, canonical_entity,
                                 parse_value)

ENCODER = "intfloat/e5-small-v2"
ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "reasoner_heads"
DATA = MODELS / "data"

def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


class SharedEncoder(nn.Module):
    """One e5 encoder for every reader organelle in a process.

    Frozen by default: only the per-organelle WordHead parameters are learned, so the encoder
    weights are identical for every head and stored once, in the HF cache. With
    trainable=True the encoder is fine-tuned jointly with the heads (train_joint.py), and
    `weights` loads its fine-tuned state dict instead of the base checkpoint.
    """

    def __init__(self, encoder: str = ENCODER, local_only: bool = True, device: str = "cpu",
                 layers: tuple[int, ...] = (-1,), trainable: bool = False,
                 weights: str | None = None):
        super().__init__()
        from transformers import AutoModel
        self.name = encoder
        self.layers = tuple(layers)
        self.trainable = trainable
        self.enc = AutoModel.from_pretrained(encoder, local_files_only=local_only)
        if weights is not None:
            self.enc.load_state_dict(torch.load(weights, map_location="cpu",
                                                weights_only=False)["state_dict"])
        self.hidden = self.enc.config.hidden_size
        self.feature_dim = self.hidden * len(self.layers)
        for p in self.enc.parameters():
            p.requires_grad_(trainable)
        self.enc.eval()
        self.to(device)

    def word_features(self, input_ids, attention_mask, word_index):
        """(B, W, F) first-subtoken features per word, the chosen layers concatenated; zeros
        where word_index < 0. Gradients flow into the encoder only when trainable."""
        if not self.trainable:
            self.enc.eval()
        with torch.set_grad_enabled(self.trainable and torch.is_grad_enabled()):
            out = self.enc(input_ids=input_ids, attention_mask=attention_mask,
                           output_hidden_states=True)
            h = torch.cat([out.hidden_states[layer] for layer in self.layers], dim=-1)
            idx = word_index.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.size(-1))
            g = h.gather(1, idx)
            return g * (word_index >= 0).unsqueeze(-1)


_SHARED: dict[tuple, SharedEncoder] = {}


def shared_encoder(device: str = "cpu", encoder: str = ENCODER,
                   layers: tuple[int, ...] = (-1,), weights: str | None = None) -> SharedEncoder:
    """The one frozen encoder for this process, device, layer choice and weights file. Every
    organelle asks for it here, so loading two or more heads never loads the 133 MB encoder
    twice."""
    key = (encoder, device, tuple(layers), weights)
    if key not in _SHARED:
        _SHARED[key] = SharedEncoder(encoder, device=device, layers=layers, weights=weights)
    return _SHARED[key]


class WordHead(nn.Module):
    """Small per-organelle head over frozen word features: tag logits and, optionally, type
    logits. Input is the (B, W, H) output of SharedEncoder.word_features and, for context
    "gru", the number of valid words per row (sentence order matters across words).

    context "mlp": per-word projection only. context "gru": adds a residual bidirectional GRU
    over the words, so each tag sees its neighbours (packed, so padding never leaks in).
    """

    def __init__(self, hidden: int, n_tags: int, n_types: int = 0, width: int = 256,
                 dropout: float = 0.1, context: str = "mlp"):
        super().__init__()
        if context not in ("mlp", "gru"):
            raise ValueError(context)
        self.context = context
        # LayerNorm first: frozen e5 features have a few very large dimensions
        self.body = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout),
                                  nn.Linear(hidden, width), nn.GELU(), nn.Dropout(dropout))
        self.gru = (nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
                    if context == "gru" else None)
        self.tag = nn.Linear(width, n_tags)
        self.typ = nn.Linear(width, n_types) if n_types else None

    def forward(self, feats, lengths=None):
        z = self.body(feats)
        if self.gru is not None:
            if lengths is None:
                lengths = torch.full((z.size(0),), z.size(1), dtype=torch.long)
            lengths = lengths.clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(z, lengths, batch_first=True,
                                                       enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                      total_length=z.size(1))
            z = z + out
        return self.tag(z), (self.typ(z) if self.typ is not None else None)


def head_params(head: nn.Module) -> int:
    return sum(p.numel() for p in head.parameters())


def encode(tokenizer, words_list: list[list[str]], max_len: int = 128):
    """Tokenise word lists; returns (tensor dict, word_index (B, W) with -1 when truncated)."""
    enc = tokenizer([w if w else ["."] for w in words_list], is_split_into_words=True,
                    truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    width = max(len(w) for w in words_list)
    wi = torch.full((len(words_list), width), -1, dtype=torch.long)
    for b in range(len(words_list)):
        seen = set()
        for pos, wid in enumerate(enc.word_ids(b)):
            if wid is not None and wid not in seen:
                seen.add(wid)
                wi[b, wid] = pos
    return enc, wi


@dataclass
class Span:
    start: int
    end: int  # exclusive
    kind: str
    conf: float


def bio_spans(tags: list[str], probs: list[dict[str, float]] | None = None) -> list[Span]:
    """Greedy BIO decoding. Confidence is the mean probability of the chosen tags."""
    spans: list[Span] = []
    i = 0
    n = len(tags)
    while i < n:
        t = tags[i]
        if t == "O":
            i += 1
            continue
        kind = t[2:]
        j = i + 1
        while j < n and tags[j] == f"I-{kind}":
            j += 1
        conf = 1.0
        if probs is not None:
            conf = sum(probs[k][tags[k]] for k in range(i, j)) / (j - i)
        spans.append(Span(i, j, kind, conf))
        i = j
    return spans


def span_text(words: list[str], span: Span) -> str:
    return " ".join(words[span.start:span.end])


def batches(rows: list[dict], size: int, shuffle: bool, rng) -> list[list[dict]]:
    order = list(range(len(rows)))
    if shuffle:
        rng.shuffle(order)
    return [[rows[i] for i in order[k:k + size]] for k in range(0, len(order), size)]


def fit(head: WordHead, encoder: SharedEncoder, tokenizer, rows: list[dict], label_fn, device,
        epochs: int = 3, batch: int = 32, lr_head: float = 1e-3, seed: int = 0,
        log=print) -> None:
    """Trains only the head on frozen word features. label_fn(row) -> (tags, types)."""
    import random

    import torch.nn.functional as F
    from transformers import get_linear_schedule_with_warmup

    rng = random.Random(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr_head, weight_decay=0.01)
    steps = epochs * ((len(rows) + batch - 1) // batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    head.train()
    for ep in range(epochs):
        total, count = 0.0, 0
        for chunk in batches(rows, batch, True, rng):
            words = [r["words"] for r in chunk]
            enc, wi = encode(tokenizer, words)
            feats = encoder.word_features(enc["input_ids"].to(device),
                                          enc["attention_mask"].to(device), wi.to(device))
            labels = torch.full(wi.shape, -100, dtype=torch.long)
            type_labels = torch.full(wi.shape, -100, dtype=torch.long)
            for b, r in enumerate(chunk):
                tags, types = label_fn(r)
                for w, t in enumerate(tags):
                    if wi[b, w] >= 0:
                        labels[b, w] = t
                if types is not None:
                    for w, t in enumerate(types):
                        if wi[b, w] >= 0:
                            type_labels[b, w] = t
            tag_logits, type_logits = head(feats, (wi >= 0).sum(1))
            loss = F.cross_entropy(tag_logits.reshape(-1, tag_logits.size(-1)),
                                   labels.to(device).reshape(-1), ignore_index=-100)
            if type_logits is not None and (type_labels != -100).any():
                loss = loss + F.cross_entropy(
                    type_logits.reshape(-1, type_logits.size(-1)),
                    type_labels.to(device).reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            count += 1
        log(f"epoch {ep + 1}/{epochs} mean loss {total / max(count, 1):.4f}")
    head.eval()


@torch.no_grad()
def predict(head: WordHead, encoder: SharedEncoder, tokenizer, rows: list[dict], device,
            batch: int = 64):
    """Yields per row (word_probs (W, T), type_probs (W, K) or None) as Python lists."""
    out = []
    head.eval()
    for k in range(0, len(rows), batch):
        chunk = rows[k:k + batch]
        words = [r["words"] for r in chunk]
        enc, wi = encode(tokenizer, words)
        feats = encoder.word_features(enc["input_ids"].to(device),
                                      enc["attention_mask"].to(device), wi.to(device))
        tag_logits, type_logits = head(feats, (wi >= 0).sum(1).to(device))
        tp = torch.softmax(tag_logits, -1).cpu()
        ty = torch.softmax(type_logits, -1).cpu() if type_logits is not None else None
        for b, r in enumerate(chunk):
            n = len(r["words"])
            tags_p = [tp[b, w].tolist() if wi[b, w] >= 0 else None for w in range(n)]
            types_p = None
            if ty is not None:
                types_p = [ty[b, w].tolist() if wi[b, w] >= 0 else None for w in range(n)]
            out.append((tags_p, types_p))
    return out
