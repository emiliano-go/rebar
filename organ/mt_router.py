"""Lazy singleton for the query-domain router NN."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from model.turn_router import TurnRouter, TurnRouterConfig
from training.mt_ecosystem_data import ECOSYSTEMS


@lru_cache(maxsize=1)
def _model(path, device):
    data = torch.load(path, map_location=device, weights_only=False)
    cfg_data = dict(data.get("config", {}))
    cfg_data.pop("tokenizer", None)
    cfg = TurnRouterConfig(**cfg_data)
    model = TurnRouter(cfg).to(device)
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model


def get_router(path=None, device=None):
    path = path or os.environ.get(
        "REBAR_MT_ROUTER_CKPT", "models/mt_router/turn_router.pt")
    device = device or os.environ.get("REBAR_MT_ROUTER_DEVICE", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    return _model(str(path), device)


def route(text, path=None, device=None):
    model = get_router(path=path, device=device)
    return model.route(text, device=next(model.head.parameters()).device)


def tool_text(name, spec):
    spec = spec if isinstance(spec, dict) else {}
    params = spec.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    ptext = ", ".join(
        f"{k}:{v.get('type', 'any') if isinstance(v, dict) else 'any'}"
        for k, v in list((props or {}).items())[:16])
    return f"Tool: {name}. Parameters: {ptext}"


def _tool_tokens(name, spec):
    import re
    props = ((spec.get("parameters") or {}).get("properties")
             if isinstance(spec.get("parameters"), dict) else {}) or {}
    return set(re.findall(r"[a-z0-9]+", str(name or "").lower())), \
        {str(k).lower() for k in props}


_SIG_CACHE = None


def _signatures():
    global _SIG_CACHE
    if _SIG_CACHE is None:
        _SIG_CACHE = {}
        for eco in ECOSYSTEMS:
            items = []
            for op_name, op in eco["tools"].items():
                props = (op.get("parameters") or {}).get("properties") or {}
                items.append((set(op["aliases"]),
                              {str(k).lower() for k in props}))
            _SIG_CACHE[eco["name"]] = items
    return _SIG_CACHE


def signature_domain(name, spec):
    """Best generic ecosystem domain by param-signature/name overlap."""
    nt, pt = _tool_tokens(name, spec)
    best, best_s = "general", 0.0
    for domain, items in _signatures().items():
        score = 0.0
        for aliases, params in items:
            p_j = len(pt & params) / max(1, len(pt | params))
            n_hit = 1.0 if str(name).lower() in {a.lower() for a in aliases} else 0.0
            if not n_hit and len(nt & {t for a in aliases for t in
                                      __import__("re").findall(r"[a-z0-9]+", a)}) > 0:
                n_hit = 0.4
            score = max(score, 0.75 * p_j + 0.25 * n_hit)
        if score > best_s:
            best, best_s = domain, score
    return best if best_s >= 0.6 else "general"


def route_tool(name, spec, path=None, device=None):
    sig = signature_domain(name, spec)
    if sig != "general":
        return sig, 1.0, {}
    p = path or os.environ.get(
        "REBAR_MT_TOOL_ROUTER_CKPT", "models/mt_router/tool_router2.pt")
    model = get_router(path=p, device=device)
    return model.route(tool_text(name, spec),
                       device=next(model.head.parameters()).device)
