"""Lazy singleton for the single-vs-multi call mode router."""
from __future__ import annotations

import os
from functools import lru_cache

import torch

from model.turn_router import TurnRouter, TurnRouterConfig


@lru_cache(maxsize=1)
def get_mode_router(path=None, device=None):
    path = path or os.environ.get(
        "REBAR_MT_MODE_ROUTER_CKPT", "models/mt_router/mode_router.pt")
    device = device or os.environ.get("REBAR_MT_MODE_ROUTER_DEVICE", "cuda")
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    data = torch.load(path, map_location=device, weights_only=False)
    cfg_data = dict(data.get("config", {}))
    cfg_data.pop("tokenizer", None)
    cfg = TurnRouterConfig(**cfg_data)
    model = TurnRouter(cfg).to(device)
    model.load_state_dict(data["state_dict"]); model.eval()
    return model


def route_mode(text):
    model = get_mode_router()
    z = model.logits([str(text or "")],
                     device=next(model.head.parameters()).device)[0]
    probs = torch.softmax(z.detach(), -1)
    return int(torch.argmax(probs).item()), float(probs.max())
