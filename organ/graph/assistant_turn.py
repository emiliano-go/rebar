"""Questions about the assistant itself: who it is, what it can do, the time, the chat so far.

A small classifier (e5-small with one linear head, trained jointly) picks the intent; code
checks the guards and writes the reply from catalog messages and real values only.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from core_py import attest, voice_lines as voice
from model.rust_encoder import Encoder

FOLDER = Path(__file__).resolve().parents[2] / "models_rust_new" / "assistant_intent"
INTENTS = ("name", "capabilities", "getting_started", "time", "date", "relative_day", "privacy",
           "how_know", "recap", "spanish", "english", "other",
           "repeat", "greeting", "goodbye", "thanks")      # added later: the places before them stay
MAX_WORDS = 16       # longer messages carry a real request
MAX_TOKENS = 48
CONFIDENT = 0.8
_DAYS = (("day after tomorrow", 2), ("day before yesterday", -2), ("tomorrow", 1),
         ("tmrw", 1), ("yesterday", -1), ("pasado mañana", 2), ("mañana", 1), ("ayer", -1))
_CLOCK = {"time", "date", "relative_day"}


class IntentModel:
    """The fine-tuned e5-small encoder with the intent head, on the Rust encoder."""

    def __init__(self, folder: Path = FOLDER) -> None:
        self.encoder = Encoder(folder, MAX_TOKENS)  # missing model: raise
        self.encoder.tokenizer.no_truncation()      # each output cuts at its own length

    def __call__(self, text: str, among: Sequence[str] = ()) -> tuple[str, float]:
        """The likeliest intent; `among`: it is known to be one of these."""
        enc = self.encoder.tokenizer.encode(text.lower())
        ids, types = enc.ids[:MAX_TOKENS], enc.type_ids[:MAX_TOKENS]
        pooled = self.encoder.hidden(ids, types).mean(axis=0)
        logits = self.encoder.layer("intent", pooled).astype(np.float64)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        if among:
            intents = INTENTS[: len(probs)]
            probs = np.where(np.isin(intents, list(among)), probs, 0.0)
            total = probs.sum()
            if total > 0:
                probs /= total
        best = int(probs.argmax())
        return INTENTS[best], float(probs[best])


_MODEL: list[Any] = []


def model() -> Any:
    """The one loaded encoder, shared with the message-kind output."""
    if not _MODEL:
        _MODEL.append(IntentModel())
    return _MODEL[0]


def clock(text: str) -> str:
    """Which question about the clock this is, once it is known to be one."""
    return model()(text, sorted(_CLOCK))[0]


def classify(text: str) -> str:
    """The intent of a short message, or "other" when it is long or the model is unsure."""
    if not text.strip() or len(text.split()) > MAX_WORDS:
        return "other"
    intent, sure = model()(text)
    return intent if sure >= CONFIDENT else "other"


def reply_language(texts: Sequence[str], detect=classify) -> str:
    """The language last asked for in this chat ("" when none was)."""
    for text in reversed(list(texts)[-12:]):
        intent = detect(text)
        if intent in ("spanish", "english"):
            return "es" if intent == "spanish" else "en"
    return ""


def _offset(text: str) -> int | None:
    low = text.lower()
    return next((days for word, days in _DAYS if word in low), None)


def answer(text: str, history: Sequence[str], name: str = "Rebar", detect=classify,
           now: datetime | None = None, said: str = "") -> tuple[str, str] | None:
    """(intent, reply) for a message about the assistant, else None. `history` is the
    earlier user messages of this chat, oldest first; `said` the assistant's last reply."""
    intent = detect(text)
    if intent == "other":
        return None
    now = now or datetime.now().astimezone()
    attest.read("table", name)

    def say(key: str, **slots: Any) -> str:
        return voice.say(None, key, _extra=(text, len(history)), **slots)

    if intent == "relative_day":
        days = _offset(text)
        earlier = detect(history[-1]) if history else "other"
        if days is None or (earlier not in _CLOCK and len(text.split()) <= 3):
            return None
        return intent, say("assistant.day", date=attest.read("clock", voice.date_words(
            (now + timedelta(days=days)).date(), now.date())))
    if intent == "time":
        return intent, say("assistant.time", time=attest.read("clock", voice.time_words(now)))
    if intent == "date":
        return intent, say("assistant.date", date=attest.read("clock", voice.date_words(now.date(), now.date())))
    if intent == "name":
        return intent, say("assistant.name", name=name)
    if intent == "capabilities":
        return intent, " ".join(say(f"assistant.can_{part}", name=name)
                                for part in ("open", "records", "more", "close"))
    if intent == "repeat":
        # the same again; its first sentence when it was long
        first = re.split(r"(?<=[.!?])\s+", said.strip())[0]
        return (intent, first if len(said) > 160 else said.strip()) if said.strip() else None
    if intent == "recap":
        asked = [re.sub(r"\s+", " ", t).strip() for t in history if t.strip()][-6:]
        if not asked:
            return intent, say("assistant.recap_empty")
        return intent, say("assistant.recap",
                           items=voice.join_words([f"“{t[:60]}”" for t in asked]))
    return intent, say({"getting_started": "assistant.start"}.get(intent, f"assistant.{intent}"))
