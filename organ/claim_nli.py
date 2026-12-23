"""Optional NLI judge for claim verification (transformers + torch).

A small cross-encoder decides whether an evidence sentence entails,
contradicts or is neutral about a declarative hypothesis.  The model is
loaded lazily and cached; when torch/transformers or the model are not
available, ``get_judge`` returns None and claim_verify keeps its lexical
fallback.  No network access happens here after the model is cached.
"""
from __future__ import annotations

import os
import re
import threading
from typing import List, Optional, Sequence, Tuple

_MODEL_NAME = os.environ.get(
    "REBAR_CLAIM_NLI_MODEL",
    "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
_LOCK = threading.Lock()
_STATE = {"loaded": False, "tokenizer": None, "model": None, "labels": {}}
_MAX_LEN = 192


def _aux_words():
    return {"is", "are", "was", "were", "can", "could", "will", "would",
            "should", "has", "have", "had", "do", "does", "did"}


def declarative(question: str) -> str:
    """Turn a yes/no question into a declarative hypothesis sentence.

    Word-order conversion only; no model is needed for this.  The result
    is grammatical enough for an NLI premise/hypothesis pair and keeps the
    question's own words.
    """
    q = " ".join(str(question or "").strip().split()).rstrip("?!. ")
    toks = q.split()
    if not toks:
        return q
    aux = toks[0].lower()
    if aux not in _aux_words():
        # already statement-shaped
        return q
    rest = toks[1:]
    if not rest:
        return q
    # subject: optional determiner + head (1 word, or 2 if both look like a
    # proper name like "Mount Everest" / "United States")
    i = 0
    while i < len(rest) and rest[i].lower() in ("the", "a", "an"):
        i += 1
    j = i
    if j < len(rest):
        j += 1
        if (j < len(rest) and rest[j - 1][:1].isupper()
                and rest[j][:1].isupper()
                and rest[j].lower() not in ("the", "a", "an", "is", "are",
                                            "was", "were", "can", "does",
                                            "do", "did", "has", "have",
                                            "in", "of", "on", "at", "to",
                                            "for", "and", "or")):
            j += 1
    subject = " ".join(rest[i:j])
    pred = rest[j:]
    if not subject or not pred:
        return q
    if aux in ("do", "does", "did"):
        verb = pred[0]
        if aux == "does" and not verb.lower().endswith("s"):
            if verb.lower().endswith(("ch", "sh", "x", "z", "o")):
                verb = verb + "es"
            elif verb.lower().endswith("y") and len(verb) > 1 \
                    and verb[-2].lower() not in "aeiou":
                verb = verb[:-1] + "ies"
            else:
                verb = verb + "s"
        elif aux == "did":
            if verb.lower().endswith("e"):
                verb = verb + "d"
            elif verb.lower().endswith("y") and len(verb) > 1 \
                    and verb[-2].lower() not in "aeiou":
                verb = verb[:-1] + "ied"
            else:
                verb = verb + "ed"
        return " ".join([subject, verb] + pred[1:])
    return " ".join([subject, aux] + pred)


def get_judge():
    """Load and cache the NLI model, or return None when unavailable."""
    if _STATE["loaded"]:
        return _STATE
    with _LOCK:
        if _STATE["loaded"]:
            return _STATE
        _STATE["loaded"] = True
        try:
            import torch  # noqa: F401
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
            name = _MODEL_NAME
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSequenceClassification.from_pretrained(name)
            model.eval()
            labels = {int(k): str(v).lower()
                      for k, v in model.config.id2label.items()}
            _STATE.update(tokenizer=tok, model=model, labels=labels)
        except Exception:
            _STATE.update(tokenizer=None, model=None, labels={})
        return _STATE


def available() -> bool:
    model = get_judge()
    return bool(model.get("model") is not None)


def score_batch(pairs: Sequence[Tuple[str, str]],
                batch_size: int = 16) -> List[dict]:
    """Score (premise, hypothesis) pairs -> [{entailment, contradiction, neutral}]."""
    model = get_judge()
    if model.get("model") is None or not pairs:
        return []
    import torch
    tok = model["tokenizer"]
    net = model["model"]
    labels = model["labels"]
    out: List[dict] = []
    with _LOCK:
        for start in range(0, len(pairs), batch_size):
            batch = list(pairs[start:start + batch_size])
            enc = tok([p[0][:1000] for p in batch],
                      [p[1] for p in batch],
                      padding=True, truncation=True, max_length=_MAX_LEN,
                      return_tensors="pt")
            with torch.no_grad():
                logits = net(**enc).logits
            probs = torch.softmax(logits, dim=-1).tolist()
            for row in probs:
                d = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
                for idx, value in enumerate(row):
                    name = labels.get(idx, str(idx))
                    if name in d:
                        d[name] = float(value)
                out.append(d)
    return out
