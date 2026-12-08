"""The two layer primitives an arm needs to load, kept here so a bare
checkout runs without the training repository.

`v2.py` prefers `byte_agent.model` when it is importable and falls back to
this file otherwise. The definitions are identical to the ones there,
including the parameter names, so a checkpoint loads either way:

    RMSNorm(dim)          weight (dim,)
    SwiGLU(cfg)           w1 (ffn_hidden, d_model)
                          w3 (ffn_hidden, d_model)
                          w2 (d_model, ffn_hidden)

No biases, matching the trained checkpoints.
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class SwiGLU(nn.Module):
    """Gated feed-forward. Takes a config object with `d_model` and
    `ffn_hidden`, which is how `v2.py` builds it."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
