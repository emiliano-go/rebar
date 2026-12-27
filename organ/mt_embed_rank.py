"""Semantic method ranking via a frozen sentence embedder."""
from __future__ import annotations

import threading
from typing import Any

_MODEL = None
_TOK = None
_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()
_MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"


def _load():
    global _MODEL, _TOK
    if _MODEL is not None:
        return _MODEL, _TOK
    import torch
    from transformers import AutoModel, AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(_MODEL_PATH, local_files_only=True)
    _MODEL = AutoModel.from_pretrained(_MODEL_PATH, local_files_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _MODEL = _MODEL.to(dev).eval()
    return _MODEL, _TOK


def _encode(texts):
    import torch
    model, tok = _load()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(texts), 64):
        batch = tok(texts[i:i + 64], padding=True, truncation=True,
                    max_length=160, return_tensors="pt").to(dev)
        with torch.no_grad():
            h = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        vec = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        out.append(torch.nn.functional.normalize(vec, dim=-1).cpu())
    return torch.cat(out)


def rank_methods(clause: str, methods):
    import torch
    global _CACHE
    specs = []
    for m in methods:
        desc = str(getattr(m, "description", "") or "")
        if "tool description:" in desc.lower():
            desc = desc.split("Tool description:", 1)[1]
        name = str(getattr(m, "name", "") or "")
        params = ", ".join(getattr(m, "params", []) or [])
        specs.append(f"{name}: {desc[:300]} params={params}"[:500])
    with _LOCK:
        missing = [s for s in specs if s not in _CACHE]
        if missing:
            vecs = _encode(missing)
            for s, v in zip(missing, vecs):
                _CACHE[s] = v
        qv = _encode([str(clause or "")])[0]
        scores = [(qv @ _CACHE[s]).item() for s in specs]
    return scores
