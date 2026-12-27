"""Sentence embedder for the concept index, loaded from the local Hugging Face cache only.

Two models are allowed. Each text is mean-pooled over its tokens and L2-normalized, so the
dot product of two vectors is their cosine. The e5 model needs its "query: " prefix on every
text, so the prefix is added here and never by the caller. Nothing is downloaded: loading
fails with EmbedderError when the model is not in the cache.
"""

from __future__ import annotations

ALLOWED_MODELS = {
    "intfloat/e5-small-v2": "query: ",
    "sentence-transformers/all-MiniLM-L6-v2": "",
}


class EmbedderError(ValueError):
    """The embedder cannot be loaded or was given bad input. `reason` is a snake_case code."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


class Embedder:
    """Callable: list of texts -> list of unit-length float vectors. CPU only."""

    def __init__(self, name: str, tokenizer: object, model: object, prefix: str) -> None:
        self.name = name
        self._tokenizer = tokenizer
        self._model = model
        self._prefix = prefix

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise EmbedderError("wrong_type", "embedder takes a list of strings")
        if not texts:
            return []
        import torch

        batch = self._tokenizer([self._prefix + t for t in texts], padding=True,
                                truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            hidden = self._model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            unit = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return [[float(x) for x in row] for row in unit.tolist()]


def load_embedder(name: str) -> Embedder:
    """Load one of ALLOWED_MODELS from the local cache. Raises EmbedderError otherwise."""
    if name not in ALLOWED_MODELS:
        raise EmbedderError("unknown_model", f"{name!r} is not an allowed embedding model")
    import torch
    from transformers import AutoModel, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModel.from_pretrained(name, local_files_only=True)
    except OSError as error:
        raise EmbedderError("not_cached", f"{name} is not in the local Hugging Face cache") \
            from error
    model.eval()
    model.to(torch.device("cpu"))
    return Embedder(name, tokenizer, model, ALLOWED_MODELS[name])
