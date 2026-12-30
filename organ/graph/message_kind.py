"""What kind of message this is: a second output of the assistant-intent encoder.

    ranked("whats left on the list") -> [("ask", 0.97), ("change", 0.01), ...]

The message before it is read too, so "and her number?" is known for the follow-up it is.
"""
from __future__ import annotations

import numpy as np

from organ.graph import assistant_turn

KINDS = ("change", "ask", "compute", "lookup", "clock", "chat", "read", "cannot", "write")      # the last added later: a model without it never says it
MAX_TOKENS = 96
HEAD = "kind"


def words(text: str) -> str:
    """The words as the head reads them: case and end marks carry no meaning in chat."""
    return " ".join(text.lower().replace("\u2019", "'").split()).rstrip("?.! ") or text


def ranked(text: str, before: str = "") -> list[tuple[str, float]]:
    """Every kind with its chance, likeliest first."""
    model = assistant_turn.model()
    pair = (words(text), words(before)) if before.strip() else (words(text),)
    enc = model.encoder.tokenizer.encode(*pair)
    ids, types = enc.ids[:MAX_TOKENS], enc.type_ids[:MAX_TOKENS]
    logits = model.encoder.layer(HEAD, model.encoder.hidden(ids, types).mean(axis=0)).astype(np.float64)
    chances = np.exp(logits - logits.max())
    chances /= chances.sum()
    return [(KINDS[i], float(chances[i])) for i in chances.argsort()[::-1]]
