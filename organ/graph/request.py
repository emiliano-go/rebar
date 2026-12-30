"""What a request asks for, read once by one encoder with five outputs (training/request/train.py).

    answer(text)     what kind of answer it wants: "date", "money", "person", ...
    own(text)        is it about the asker's own affairs?
    asked_out(text)  did they ask for an outside search?
    act(text)        "gives" information, "wants" it, or wants something "done"
    referent(text)   "closed" when it says who and what it is about, else "person" or "thing"

`own` guards privacy, so it is judged by the cut that training measured, not by the likelier label.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from model.rust_encoder import Encoder

ANSWER = ("date", "duration", "money", "count", "person", "place", "phone", "email", "role", "org", "name",
          "color", "yesno", "preference", "choice", "other")
ACT = ("gives", "wants", "done")       # tells something, asks to be told, asks for something to be done
REFERENT = ("closed", "person", "thing")
HEADS = {"answer": ANSWER, "own": (False, True), "asked_out": (False, True), "referent": REFERENT, "act": ACT}
FOLDER = Path(__file__).resolve().parents[2] / "models_rust_new" / "request"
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
        if head + ".weight" not in encoder.head:
            continue            # the installed weights do not have this output
        logits = encoder.layer(head, state).astype(np.float64)
        chances = np.exp(logits - logits.max())
        out[head] = chances / chances.sum()
    return out


def _best(head: str, text: str):
    chances = read(text)
    if head not in chances:
        raise KeyError(f"request head has no '{head}' output in the installed weights")
    return HEADS[head][int(chances[head].argmax())]


def answer(text: str) -> str:
    return _best("answer", text)


def own(text: str) -> bool:
    return bool(read(text)["own"][1] >= _model()[1])


def asked_out(text: str) -> bool:
    return _best("asked_out", text)


def act(text: str) -> str:
    return _best("act", text)


def referent(text: str) -> str:
    return _best("referent", text)
