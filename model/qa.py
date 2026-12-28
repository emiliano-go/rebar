"""Extractive question answering over a sentence, from the local Hugging Face cache only.

Given a question and one or more contexts, returns for each context the best answer span
(an exact substring of that context) and a score margin: best span score minus the null-answer
score. A positive margin means the model prefers an answer to "no answer". CPU only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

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


class QAModel:
    def __init__(self, name: str, tokenizer: object, model: object) -> None:
        self.name = name
        self._tokenizer = tokenizer
        self._model = model

    def answer(self, question: str, contexts: list[str]) -> list[SpanAnswer | None]:
        """One result per context, in order. None when the null answer wins."""
        if not isinstance(question, str) or not question.strip():
            raise QAError("empty_question", "question must be non-empty")
        if not isinstance(contexts, list) or not all(isinstance(c, str) for c in contexts):
            raise QAError("wrong_type", "contexts must be a list of strings")
        if not contexts:
            return []
        import torch

        batch = self._tokenizer([question] * len(contexts), contexts, padding=True,
                                truncation="only_second", max_length=384,
                                return_offsets_mapping=True, return_tensors="pt")
        offsets = batch.pop("offset_mapping")
        with torch.no_grad():
            out = self._model(**{k: v for k, v in batch.items()})
        results: list[SpanAnswer | None] = []
        for row, context in enumerate(contexts):
            seq_ids = batch.sequence_ids(row)
            starts = out.start_logits[row].tolist()
            ends = out.end_logits[row].tolist()
            null = starts[0] + ends[0]
            best = None
            ctx_tokens = [i for i, s in enumerate(seq_ids) if s == 1]
            for i in ctx_tokens:
                for j in ctx_tokens:
                    if j < i or j - i >= MAX_ANSWER_TOKENS:
                        continue
                    score = starts[i] + ends[j]
                    if best is None or score > best[0]:
                        best = (score, i, j)
            if best is None:
                results.append(None)
                continue
            score, i, j = best
            start = int(offsets[row][i][0])
            end = int(offsets[row][j][1])
            text = context[start:end]
            margin = score - null
            if not text.strip() or margin <= 0:
                results.append(None)
                continue
            results.append(SpanAnswer(text, start, end, margin))
        return results


#: Models served by the Rust encoder, by their folder under models/rust.
def _model_ids() -> dict:
    path = (Path(__file__).resolve().parents[1] / "configs" /
            "runtime_policy.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict((data.get("entries", {}).get("model_ids") or {}))
    except (OSError, ValueError, TypeError):
        return {}


_MODEL_IDS = _model_ids()
RUST_READERS = {
    str(_MODEL_IDS.get("qa_reader", "reader")): "reader",
    str(_MODEL_IDS.get("qa_reader_small", "reader-small")): "reader-small",
}


def load_qa(name: str) -> QAModel:
    """Load an extractive-QA model from the local cache only.

    The caller names the model (a "owner/name" id). The models in RUST_READERS run on the
    Rust encoder and need `python -m scripts.export_rust_models` once; a missing export is
    an error. Nothing is downloaded: a model that is not cached raises QAError("not_cached").
    """
    if not isinstance(name, str) or name.count("/") != 1 or not name.strip():
        raise QAError("bad_model_id", "model id must be 'owner/name'")
    if name in RUST_READERS:
        from model.rust_encoder import MODELS, Reader

        return Reader(MODELS / RUST_READERS[name])
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForQuestionAnswering.from_pretrained(name, local_files_only=True)
    except OSError as error:
        raise QAError("not_cached", f"{name} is not in the local Hugging Face cache") from error
    model.eval()
    model.to(torch.device("cpu"))
    return QAModel(name, tokenizer, model)
