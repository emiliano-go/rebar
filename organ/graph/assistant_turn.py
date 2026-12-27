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

from core_py import voice_lines as voice

ENCODER = "intfloat/e5-small-v2"
MODEL = Path(__file__).resolve().parents[2] / "models" / "assistant_intent" / "intent.pt"
INTENTS = ("name", "capabilities", "getting_started", "time", "date", "relative_day", "privacy",
           "how_know", "recap", "spanish", "english", "other")
MAX_WORDS = 16       # longer messages carry a real request
CONFIDENT = 0.8
_DAYS = (("day after tomorrow", 2), ("day before yesterday", -2), ("tomorrow", 1),
         ("tmrw", 1), ("yesterday", -1), ("pasado mañana", 2), ("mañana", 1), ("ayer", -1))
_CLOCK = {"time", "date", "relative_day"}


class IntentModel:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        saved = torch.load(MODEL, map_location="cpu", weights_only=True)  # missing file: raise
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
        self.encoder = AutoModel.from_pretrained(ENCODER, local_files_only=True)
        self.encoder.load_state_dict(saved["encoder"])
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, len(INTENTS))
        self.head.load_state_dict(saved["head"])
        self.encoder.eval()
        self.head.eval()

    def __call__(self, text: str) -> tuple[str, float]:
        with self.torch.inference_mode():
            batch = self.tokenizer([text.lower()], truncation=True, max_length=48,
                                   return_tensors="pt")
            hidden = self.encoder(**batch).last_hidden_state.mean(1)
            probs = self.head(hidden).softmax(-1)[0]
        best = int(probs.argmax())
        return INTENTS[best], float(probs[best])


_MODEL: list[Any] = []


def classify(text: str) -> str:
    """The intent of a short message, or "other" when it is long or the model is unsure."""
    if not text.strip() or len(text.split()) > MAX_WORDS:
        return "other"
    if not _MODEL:
        _MODEL.append(IntentModel())
    intent, sure = _MODEL[0](text)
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
           now: datetime | None = None) -> tuple[str, str] | None:
    """(intent, reply) for a message about the assistant, else None. `history` is the
    earlier user messages of this chat, oldest first."""
    intent = detect(text)
    if intent == "other":
        return None
    now = now or datetime.now().astimezone()

    def say(key: str, **slots: Any) -> str:
        return voice.say(None, key, _extra=(text, len(history)), **slots)

    if intent == "relative_day":
        days = _offset(text)
        earlier = detect(history[-1]) if history else "other"
        if days is None or (earlier not in _CLOCK and len(text.split()) <= 3):
            return None
        return intent, say("assistant.day", date=voice.date_words(
            (now + timedelta(days=days)).date(), now.date()))
    if intent == "time":
        return intent, say("assistant.time", time=voice.time_words(now))
    if intent == "date":
        return intent, say("assistant.date", date=voice.date_words(now.date(), now.date()))
    if intent == "name":
        return intent, say("assistant.name", name=name)
    if intent == "capabilities":
        return intent, " ".join(say(f"assistant.can_{part}", name=name)
                                for part in ("open", "records", "more", "close"))
    if intent == "recap":
        asked = [re.sub(r"\s+", " ", t).strip() for t in history if t.strip()][-6:]
        if not asked:
            return intent, say("assistant.recap_empty")
        return intent, say("assistant.recap",
                           items=voice.join_words([f"“{t[:60]}”" for t in asked]))
    return intent, say({"getting_started": "assistant.start"}.get(intent, f"assistant.{intent}"))
