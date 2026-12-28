"""Extractive question answering over a sentence, from the local Hugging Face cache only.

Given a question and one or more contexts, returns for each context the best answer span
(an exact substring of that context) and a score margin: best span score minus the null-answer
score. A positive margin means the model prefers an answer to "no answer". CPU only.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_ANSWER_TOKENS = 30


class QAError(ValueError):
    """The QA model cannot be loaded or was given bad input. `reason` is a snake_case code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


@dataclass(frozen=True)
class SpanAnswer:
    """Best answer in one context. `text` is context[start:end]; margin = span - null score."""

    text: str
    start: int
    end: int
    margin: float


#: Models served by the Rust encoder, by their folder under models/rust.
RUST_READERS = {"deepset/roberta-base-squad2": "reader",
                "deepset/minilm-uncased-squad2": "reader-small"}


def load_qa(name: str):
    """Load an extractive-QA model from the local Rust export. Nothing is downloaded.

    The caller names the model (an "owner/name" id). Only the models in RUST_READERS exist:
    they run on model.rust_encoder.Reader from a folder written by
    `python -m scripts.export_rust_models`. Any other name is an error, and a missing export
    raises QAError("not_cached"). There is no torch or transformers path.
    """
    if not isinstance(name, str) or name.count("/") != 1 or not name.strip():
        raise QAError("bad_model_id", "model id must be 'owner/name'")
    if name not in RUST_READERS:
        raise QAError("not_rust", f"{name} has no Rust export (see RUST_READERS)")
    from model.rust_encoder import MODELS, Reader

    folder = MODELS / RUST_READERS[name]
    if not (folder / "model.safetensors").is_file():
        raise QAError("not_cached", f"{folder} has no export; run scripts.export_rust_models")
    return Reader(folder)
