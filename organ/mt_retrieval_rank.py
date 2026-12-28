"""Learned E5 method retriever trained on open schema-doc queries."""
from __future__ import annotations

import os
import threading
from pathlib import Path

_MODEL = None
_TOK = None
_META = None
_CACHE = {}
_LOCK = threading.Lock()


def _load():
    global _MODEL, _TOK, _META
    if _MODEL is not None:
        return _MODEL, _TOK, _META
    import torch
    from transformers import AutoModel, AutoTokenizer

    path = os.environ.get("REBAR_MT_RETRIEVAL_CKPT")
    if not path:
        raise RuntimeError("REBAR_MT_RETRIEVAL_CKPT is not set")
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    _TOK = AutoTokenizer.from_pretrained(
        ck["base_model"], local_files_only=True)
    model = AutoModel.from_pretrained(
        ck["base_model"], local_files_only=True)
    sd = {k[len("encoder."):] if k.startswith("encoder.") else k: v
          for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _MODEL = model.to(dev).eval()
    _META = ck
    return _MODEL, _TOK, _META


def _encode(texts):
    import torch
    model, tok, meta = _load()
    dev = next(model.parameters()).device
    out = []
    maxlen = int(meta.get("max_length", 128))
    for i in range(0, len(texts), 64):
        batch = tok(texts[i:i + 64], padding=True, truncation=True,
                    max_length=maxlen, return_tensors="pt").to(dev)
        with torch.no_grad():
            h = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        out.append(torch.nn.functional.normalize(v, dim=-1).cpu())
    return torch.cat(out)


def _doc(method):
    desc = str(getattr(method, "description", "") or "")
    if "tool description:" in desc.lower():
        desc = desc.split("Tool description:", 1)[1]
    return str(getattr(method, "name", "")) + ": " + desc[:320]


def rank_methods(clause, methods):
    import torch
    global _CACHE
    with _LOCK:
        model, tok, meta = _load()
        q = _encode([meta.get("query_prefix", "query: ") + str(clause or "")])[0]
        docs = [_doc(m) for m in methods]
        missing = [d for d in docs if d not in _CACHE]
        if missing:
            vecs = _encode([meta.get("passage_prefix", "passage: ") + d
                            for d in missing])
            for d, v in zip(missing, vecs):
                _CACHE[d] = v
        scores = []
        for d in docs:
            scores.append(float(q @ _CACHE[d]))
    return scores
