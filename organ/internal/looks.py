"""Read a long text in many small looks and return the best sentences, with where they are.

Two cheap filters over every window, shared words and nearness in meaning (cached, so a text
is embedded once), pick which windows get a close look (a cross-encoder); then the sentences of the best windows are ranked. Nothing is rewritten: every result is a
slice of the source text.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

RANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
WINDOW = 6          # sentences per look
STRIDE = 3          # half a window of overlap, so no sentence pair is ever split apart
CLOSE_LOOKS = 24    # windows that get the close look: the budget per question
EMBEDDER = "intfloat/e5-small-v2"
CACHED = 20_000     # window vectors kept
_END = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"\w+")
_STOP = frozenset("a an the is are was were of to in on for and or my me i it that this what where "
                  "when who which how do does did can could you your with at from be".split())

Scorer = Callable[[str, list[str]], Sequence[float]]


@dataclass(frozen=True)
class Found:
    text: str
    start: int  # character offset in the source
    score: float


def sentences(text: str) -> list[tuple[int, str]]:
    out, at = [], 0
    for found in [*_END.finditer(text), None]:
        end = found.start() if found else len(text)
        if text[at:end].strip():
            out.append((at, text[at:end]))
        at = found.end() if found else end
    return out


def _terms(text: str) -> list[str]:
    words = [w for w in _WORD.findall(text.lower()) if w not in _STOP]
    return [w[:6] for w in words]  # crude stem: "meeting" and "meetings" match


def _word_match(question: str, windows: list[str]) -> list[float]:
    docs = [Counter(_terms(w)) for w in windows]
    lengths = [sum(d.values()) or 1 for d in docs]
    mean = sum(lengths) / len(lengths)
    scores = [0.0] * len(docs)
    for term in set(_terms(question)):
        having = sum(term in d for d in docs)
        if not having:
            continue
        rare = math.log(1 + (len(docs) - having + 0.5) / (having + 0.5))
        for i, doc in enumerate(docs):
            seen = doc[term]
            scores[i] += rare * seen * 2.2 / (seen + 1.2 * (0.25 + 0.75 * lengths[i] / mean))
    return scores


_MODEL: list = []


def cross_encoder(question: str, texts: list[str]) -> list[float]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not _MODEL:  # a model that cannot load is an error: there is no weaker substitute
        _MODEL.append((AutoTokenizer.from_pretrained(RANKER, local_files_only=True),
                       AutoModelForSequenceClassification.from_pretrained(
                           RANKER, local_files_only=True).eval()))
    tokenizer, model = _MODEL[0]
    out: list[float] = []
    with torch.inference_mode():
        for at in range(0, len(texts), 16):
            chunk = texts[at:at + 16]
            batch = tokenizer([question] * len(chunk), chunk, truncation="only_second",
                              max_length=384, padding=True, return_tensors="pt")
            out += model(**batch).logits.squeeze(-1).tolist()
    return out


_EMBEDDER: list = []
_VECTORS: dict[str, object] = {}


def _embed(texts: list[str]):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if not _EMBEDDER:
        _EMBEDDER.append((AutoTokenizer.from_pretrained(EMBEDDER, local_files_only=True),
                          AutoModel.from_pretrained(EMBEDDER, local_files_only=True).eval()))
    tokenizer, model = _EMBEDDER[0]
    out = []
    with torch.inference_mode():
        for at in range(0, len(texts), 32):
            batch = tokenizer(texts[at:at + 32], truncation=True, max_length=256, padding=True,
                              return_tensors="pt")
            mask = batch["attention_mask"].unsqueeze(-1)
            mean = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(mean, dim=-1))
    return torch.cat(out)


def meaning_match(question: str, windows: list[str]) -> list[float]:
    """How near in meaning each window is to the question (e5 embeddings, cached by text)."""
    new = [w for w in dict.fromkeys(windows) if w not in _VECTORS]
    if new:
        if len(_VECTORS) + len(new) > CACHED:
            _VECTORS.clear()
            new = list(dict.fromkeys(windows))
        _VECTORS.update(zip(new, _embed(["passage: " + w for w in new])))
    query = _embed(["query: " + question])[0]
    return [float(query @ _VECTORS[w]) for w in windows]


def look(question: str, text: str, top: int = 3, close_looks: int = CLOSE_LOOKS,
         scorer: Scorer = cross_encoder,
         meaning: Callable[[str, list[str]], list[float]] | None = meaning_match) -> list[Found]:
    """The `top` sentences that best answer `question`, best first."""
    parts = sentences(text)
    if not parts:
        return []
    starts = list(range(0, max(1, len(parts) - WINDOW + STRIDE), STRIDE))
    windows = [" ".join(s for _, s in parts[i:i + WINDOW]) for i in starts]
    order = range(len(windows))
    if len(windows) > close_looks:
        by_words = _word_match(question, windows)
        ranked = [sorted(order, key=lambda i: -by_words[i])]
        if meaning is not None:
            near = meaning(question, windows)
            ranked.append(sorted(order, key=lambda i: -near[i]))
        # take turns, so each filter's best candidates get in
        merged = dict.fromkeys(i for pair in zip(*ranked) for i in pair)
        order = list(merged)[:close_looks]
    order = list(order)
    close = scorer(question, [windows[i] for i in order])
    best = [i for _, i in sorted(zip(close, order), reverse=True)[:4]]
    chosen = sorted({j for i in best for j in range(starts[i], min(starts[i] + WINDOW,
                                                                   len(parts)))})
    scores = scorer(question, [parts[j][1] for j in chosen])
    ranked = sorted(zip(scores, chosen), reverse=True)[:top]
    return [Found(parts[j][1], parts[j][0], float(s)) for s, j in ranked]
