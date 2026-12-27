"""Shared pieces for the reasoner's two token heads: encoder, batching, value parsing, spans.

Both heads sit on intfloat/e5-small-v2 (loaded from the local HF cache) and tag words, not
subwords: each word is represented by its first subtoken.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

ENCODER = "intfloat/e5-small-v2"
ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models" / "reasoner_heads"
DATA = MODELS / "data"

VALUE_TYPES = ["date_day", "date_month", "date_year", "number", "text", "bool"]
EXTRACT_TAGS = ["O", "B-ENT", "I-ENT", "B-ATTR", "I-ATTR", "B-VAL", "I-VAL"]
CUES = ["LOOKUP", "HOME", "AGE", "SINCE", "UNTIL", "COUNT"]
PLAN_TAGS = ["O"] + [f"{p}-{c}" for c in CUES for p in ("B", "I")] + \
    ["B-ENT", "I-ENT", "B-ATTR", "I-ATTR"]

MONTH_INDEX = {m: i + 1 for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def parse_value(text: str, cls: str) -> tuple[str, str] | None:
    """Normalise a value span's text for its predicted class. Returns (canonical, unit)."""
    s = re.sub(r"\s+", " ", text.strip())
    s = re.sub(r"\s+,", ",", s)
    if cls == "date_day":
        s = re.sub(r"\s*-\s*", "-", s)
        m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
        if m:
            return f"{int(m[1]):04d}-{int(m[2]):02d}-{int(m[3]):02d}", ""
        m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?(?: of)? ([A-Za-z]+)\.? (\d{4})", s)
        if m and m[2][:3].lower() in MONTH_INDEX:
            return f"{int(m[3]):04d}-{MONTH_INDEX[m[2][:3].lower()]:02d}-{int(m[1]):02d}", ""
        m = re.fullmatch(r"([A-Za-z]+)\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", s)
        if m and m[1][:3].lower() in MONTH_INDEX:
            return f"{int(m[3]):04d}-{MONTH_INDEX[m[1][:3].lower()]:02d}-{int(m[2]):02d}", ""
        return None
    if cls == "date_month":
        s = re.sub(r"\s*-\s*", "-", s)
        m = re.fullmatch(r"(\d{4})-(\d{1,2})", s)
        if m:
            return f"{int(m[1]):04d}-{int(m[2]):02d}", ""
        m = re.fullmatch(r"([A-Za-z]+)\.? (\d{4})", s)
        if m and m[1][:3].lower() in MONTH_INDEX:
            return f"{int(m[2]):04d}-{MONTH_INDEX[m[1][:3].lower()]:02d}", ""
        return None
    if cls == "date_year":
        return (s, "") if re.fullmatch(r"\d{4}", s) else None
    if cls == "number":
        m = re.fullmatch(r"(\d+(?:\.\d+)?) ?([A-Za-z]*)", s)
        if not m:
            return None
        return m[1], m[2]
    if cls == "text":
        return s.lower(), ""
    if cls == "bool":
        low = s.lower()
        if low in ("yes", "true"):
            return "true", ""
        if low in ("no", "false"):
            return "false", ""
        return None
    raise ValueError(cls)


class Tagger(nn.Module):
    """Encoder with a per-word tag head and, optionally, a per-word type head."""

    def __init__(self, n_tags: int, n_types: int = 0, encoder: str = ENCODER,
                 local_only: bool = True):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(encoder, local_files_only=local_only)
        hidden = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.tag = nn.Linear(hidden, n_tags)
        self.typ = nn.Linear(hidden, n_types) if n_types else None

    def forward(self, input_ids, attention_mask, word_index):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        idx = word_index.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.size(-1))
        g = self.drop(h.gather(1, idx))
        tag = self.tag(g)
        typ = self.typ(g) if self.typ is not None else None
        return tag, typ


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


def fit(model: Tagger, tokenizer, rows: list[dict], label_fn, device, epochs: int = 3,
        batch: int = 32, lr_enc: float = 5e-5, lr_head: float = 1e-3, seed: int = 0,
        log=print) -> None:
    """Trains the tag head (and type head when present). label_fn(row) -> (tags, types)."""
    import random

    import torch.nn.functional as F
    from transformers import get_linear_schedule_with_warmup

    rng = random.Random(seed)
    torch.manual_seed(seed)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": lr_enc},
        {"params": head_params, "lr": lr_head}], weight_decay=0.01)
    steps = epochs * ((len(rows) + batch - 1) // batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    for ep in range(epochs):
        total, count = 0.0, 0
        for chunk in batches(rows, batch, True, rng):
            words = [r["words"] for r in chunk]
            enc, wi = encode(tokenizer, words)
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
            tag_logits, type_logits = model(enc["input_ids"].to(device),
                                            enc["attention_mask"].to(device), wi.to(device))
            loss = F.cross_entropy(tag_logits.reshape(-1, tag_logits.size(-1)),
                                   labels.to(device).reshape(-1), ignore_index=-100)
            if type_logits is not None and (type_labels != -100).any():
                loss = loss + F.cross_entropy(
                    type_logits.reshape(-1, type_logits.size(-1)),
                    type_labels.to(device).reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            count += 1
        log(f"epoch {ep + 1}/{epochs} mean loss {total / max(count, 1):.4f}")
    model.eval()


@torch.no_grad()
def predict(model: Tagger, tokenizer, rows: list[dict], device, batch: int = 64):
    """Yields per row (word_probs (W, T), type_probs (W, K) or None) as Python lists."""
    out = []
    model.eval()
    for k in range(0, len(rows), batch):
        chunk = rows[k:k + batch]
        words = [r["words"] for r in chunk]
        enc, wi = encode(tokenizer, words)
        tag_logits, type_logits = model(enc["input_ids"].to(device),
                                        enc["attention_mask"].to(device), wi.to(device))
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
