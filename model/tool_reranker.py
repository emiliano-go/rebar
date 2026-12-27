"""Supervised cross-encoder reranker over (query, tool schema) pairs.

Used as a deterministic-schema-aware organ in front of the pipeline planner.
Production remains non-generative: a frozen encoder plus a small classifier.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


@dataclass
class RerankerConfig:
    model_name: str = ".cache/modernbert-base"
    max_length: int = 256
    hidden: int = 768
    dropout: float = 0.1
    extra_features: int = 6
    tokenizer: Any = field(default=None, repr=False)


def _tool_text(query: str, spec: Dict[str, Any]) -> str:
    params = spec.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    req = params.get("required") if isinstance(params, dict) else []
    parts = ["Query: " + str(query or "")]
    parts.append("Tool: " + str(spec.get("name") or ""))
    parts.append("Description: " + str(spec.get("description") or ""))
    if isinstance(props, dict) and props:
        pdesc = []
        for k, v in list(props.items())[:24]:
            v = v if isinstance(v, dict) else {}
            d = str(v.get("description") or "").strip()
            pdesc.append(f"{k}:{v.get('type', 'any')}" +
                         (f" ({d[:80]})" if d else ""))
        parts.append("Parameters: " + ", ".join(pdesc))
    if req:
        parts.append("Required: " + ", ".join(str(r) for r in req))
    return "\n".join(parts)


def lexical_features(query: str, spec: Dict[str, Any]) -> torch.Tensor:
    """Small schema-match side features; no benchmark-specific rules."""
    import re
    q = str(query or "").lower()
    qt = set(re.findall(r"[a-z0-9]+", q))
    name = str(spec.get("name") or "").lower()
    nt = set(re.findall(r"[a-z0-9]+", name))
    params = spec.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    pt = set()
    for k in (props or {}):
        pt.update(re.findall(r"[a-z0-9]+", str(k).lower()))
    desc = str(spec.get("description") or "").lower()
    dt = set(re.findall(r"[a-z0-9]+", desc))
    freqs = [
        float(len(qt & nt)) / max(1, len(nt)),
        float(len(qt & pt)) / max(1, len(pt)),
        float(len(qt & dt)) / max(1, len(dt)),
        1.0 if name and name in q else 0.0,
        float(len(nt) / max(1, len(nt | qt))),
        float(len(pt) / max(1, len(pt | qt))),
    ]
    return torch.tensor(freqs, dtype=torch.float32)


class ToolReranker(nn.Module):
    def __init__(self, cfg: RerankerConfig | None = None):
        super().__init__()
        self.cfg = cfg or RerankerConfig()
        if self.cfg.tokenizer is None:
            self.cfg.tokenizer = AutoTokenizer.from_pretrained(
                self.cfg.model_name)
        self.tokenizer = self.cfg.tokenizer
        self.encoder = AutoModel.from_pretrained(self.cfg.model_name)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()
        self.head = nn.Sequential(
            nn.Linear(self.cfg.hidden + self.cfg.extra_features,
                      self.cfg.hidden),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden, 1),
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def score_pairs(self, query: str, specs: List[Dict[str, Any]],
                    device=None) -> torch.Tensor:
        texts = [_tool_text(query, s) for s in specs]
        enc = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.cfg.max_length, return_tensors="pt")
        device = device or next(self.head.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.encoder(**enc)
            h = out.last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        extras = torch.stack([lexical_features(query, s) for s in specs])
        extras = extras.to(device)
        x = torch.cat([pooled, extras], -1)
        return self.head(x).squeeze(-1)

    def score_batch(self, queries: List[str],
                    specs_batch: List[List[Dict[str, Any]]],
                    device=None) -> List[torch.Tensor]:
        return [self.score_pairs(q, specs, device)
                for q, specs in zip(queries, specs_batch)]


def rerank_specs(reranker, query, specs, top_k=10, device=None):
    """Return top_k schema dicts ranked by the reranker."""
    specs = specs or {}
    items = list(specs.items()) if isinstance(specs, dict) else list(specs)
    names = [str((s.get("name") if isinstance(s, dict) else s))
             for _n, s in items]
    docs = [s for _n, s in items]
    if not docs:
        return {}
    scores = reranker.score_pairs(str(query or ""), docs, device=device).detach().cpu()
    order = sorted(range(len(docs)), key=lambda i: (-float(scores[i]), i))
    out = {}
    for i in order[:max(0, int(top_k))]:
        out[names[i]] = docs[i]
    return out
