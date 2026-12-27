"""Lazy inference wrapper for the cross-encoder tool reranker."""
from __future__ import annotations

import os
import math
from functools import lru_cache
from pathlib import Path

import torch

from model.tool_reranker import RerankerConfig, ToolReranker, rerank_specs


@lru_cache(maxsize=1)
def _model(path, device):
    data = torch.load(path, map_location=device, weights_only=False)
    cfg_data = dict(data.get("config", {}))
    cfg_data.pop("tokenizer", None)
    cfg = RerankerConfig(**cfg_data)
    model = ToolReranker(cfg).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model


def get_reranker(path=None, device=None):
    path = path or os.environ.get(
        "REBAR_MT_RERANKER_CKPT", "models/mt_reranker/tool_reranker3.pt")
    device = device or os.environ.get("REBAR_MT_RERANKER_DEVICE", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    return _model(str(path), device)


def rerank(query, specs, top_k=10, path=None, device=None):
    model = get_reranker(path=path, device=device)
    return rerank_specs(model, query, specs, top_k=top_k,
                        device=next(model.parameters()).device)


def _method_spec(method):
    if isinstance(method, dict):
        return method
    return {
        "name": str(getattr(method, "name", "") or ""),
        "description": str(getattr(method, "description", "") or ""),
        "parameters": {
            "properties": dict(getattr(method, "properties", {}) or {}),
            "required": list(getattr(method, "required", []) or []),
        },
    }


def score_methods(query, methods, path=None, device=None):
    """Return reranker scores keyed by method name."""
    model = get_reranker(path=path, device=device)
    docs = [_method_spec(method) for method in methods]
    if not docs:
        return {}
    scores = model.score_pairs(
        str(query or ""), docs, device=next(model.parameters()).device)
    return {str(method.name): float(score)
            for method, score in zip(methods, scores.detach().cpu().tolist())}


def blend_e5_rerank(e5, rerank_scores, weight=0.3):
    """Add a standardized reranker term to raw E5 scores.

    The E5 term keeps its original scale: the reranker signal is scaled by
    the E5 standard deviation, so weight 0 reproduces E5 exactly.
    """
    e5 = {str(k): float(v) for k, v in (e5 or {}).items()}
    if not e5 or not rerank_scores or not weight:
        return e5
    names = list(e5)
    mean = sum(e5.values()) / len(e5)
    var = sum((v - mean) ** 2 for v in e5.values()) / len(e5)
    sd = math.sqrt(var)
    rr_values = [float(rerank_scores.get(name, 0.0)) for name in names]
    rr_mean = sum(rr_values) / len(rr_values)
    rr_var = sum((v - rr_mean) ** 2 for v in rr_values) / len(rr_values)
    rr_sd = math.sqrt(rr_var)
    if not sd or not rr_sd:
        return e5
    out = {}
    for name in names:
        z = (float(rerank_scores.get(name, 0.0)) - rr_mean) / rr_sd
        out[name] = e5[name] + float(weight) * sd * z
    return out
