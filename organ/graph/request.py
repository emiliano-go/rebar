"""What a request asks for, read once by one encoder with four outputs (training/request/train.py).

    answer(text)     what kind of answer it wants: "date", "money", "person", ...
    own(text)        is it about the asker's own affairs?
    asked_out(text)  did they ask for an outside search?
    referent(text)   "closed" when it says who and what it is about, else "person" or "thing"

`own` guards privacy, so it is judged by the cut that training measured, not by the likelier label.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from model.rust_encoder import MODELS, Encoder

ANSWER = ("date", "duration", "money", "count", "person", "place", "phone", "email", "role", "org", "name",
          "color", "yesno", "preference", "choice", "other")
REFERENT = ("closed", "person", "thing")
HEADS = {"answer": ANSWER, "own": (False, True), "asked_out": (False, True), "referent": REFERENT}
FOLDER = MODELS / "request"
MAX_TOKENS = 64


@lru_cache(maxsize=1)
def _model() -> tuple[Encoder, float]:
    return Encoder(FOLDER, MAX_TOKENS), float(json.loads((FOLDER / "cut.json").read_text())["own"])


@lru_cache(maxsize=4096)
def read(text: str) -> dict[str, np.ndarray]:
    """The chances of every label of every head."""
    encoder, _ = _model()
    enc = encoder.tokenizer.encode(text)
    state = encoder.hidden(enc.ids[:MAX_TOKENS], enc.type_ids[:MAX_TOKENS]).mean(axis=0)
    out = {}
    for head in HEADS:
        logits = encoder.layer(head, state).astype(np.float64)
        chances = np.exp(logits - logits.max())
        out[head] = chances / chances.sum()
    return out


def _best(head: str, text: str):
    return HEADS[head][int(read(text)[head].argmax())]


def answer(text: str) -> str:
    return _best("answer", text)


def own(text: str) -> bool:
    return bool(read(text)["own"][1] >= _model()[1])


def asked_out(text: str) -> bool:
    return _best("asked_out", text)


def referent(text: str) -> str:
    return _best("referent", text)
