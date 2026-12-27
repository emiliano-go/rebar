"""Prelude -> shared core run k times -> coda, with decision, decode and pointer outputs.

Untrained. Sizes come from TrunkConfig; the default is a test size. The
non-looped control is the same module trained and run at loops=1 with a deeper
core, matched by parameter count.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from organ.graph.heads import ACTIONS, MAX_LOOPS


@dataclass(frozen=True)
class TrunkConfig:
    vocab: int = 259
    dim: int = 64
    heads: int = 4
    prelude: int = 1
    core: int = 2
    coda: int = 1
    max_loops: int = MAX_LOOPS


class Block(nn.Module):
    """Causal attention + SwiGLU with unit-norm residual stream (nGPT style)."""

    def __init__(self, cfg: TrunkConfig) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.up = nn.Linear(cfg.dim, 4 * cfg.dim, bias=False)
        self.down = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        self.alpha_attn = nn.Parameter(torch.full((cfg.dim,), 0.2))
        self.alpha_mlp = nn.Parameter(torch.full((cfg.dim,), 0.2))

    def forward(self, h: Tensor) -> Tensor:
        b, n, d = h.shape
        q, k, v = (t.view(b, n, self.heads, d // self.heads).transpose(1, 2)
                   for t in self.qkv(h).chunk(3, dim=-1))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = F.normalize(self.out(a.transpose(1, 2).reshape(b, n, d)), dim=-1)
        h = F.normalize(h + self.alpha_attn * (a - h), dim=-1)
        gate, value = self.up(h).chunk(2, dim=-1)
        m = F.normalize(self.down(F.silu(gate) * value), dim=-1)
        return F.normalize(h + self.alpha_mlp * (m - h), dim=-1)


@dataclass
class TrunkOutput:
    logits: Tensor    # (batch, seq, vocab): grammar-constrained decoding
    pointer: Tensor   # (batch, seq, seq): copy from an earlier position
    action: Tensor    # (batch, len(ACTIONS)) from the last real token
    depth: Tensor     # (batch, max_loops)


class LoopedTrunk(nn.Module):
    def __init__(self, cfg: TrunkConfig = TrunkConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.dim)
        self.prelude = nn.ModuleList(Block(cfg) for _ in range(cfg.prelude))
        self.core = nn.ModuleList(Block(cfg) for _ in range(cfg.core))
        self.coda = nn.ModuleList(Block(cfg) for _ in range(cfg.coda))
        # Adaptive-delta gate and loop conditioning. Conditioning starts at zero,
        # so it is the identity until training moves it.
        self.gate = nn.Linear(2 * cfg.dim, cfg.dim)
        self.cond = nn.Linear(2, 2 * cfg.dim)
        nn.init.zeros_(self.cond.weight)
        nn.init.zeros_(self.cond.bias)
        self.lm = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.ptr_q = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.ptr_k = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.action = nn.Linear(cfg.dim, len(ACTIONS))
        self.depth = nn.Linear(cfg.dim, cfg.max_loops)

    def forward(self, ids: Tensor, loops: int = 1,
                lengths: Tensor | None = None) -> TrunkOutput:
        if not 1 <= loops <= self.cfg.max_loops:
            raise ValueError(f"loops must be in 1..{self.cfg.max_loops}")
        h_in = F.normalize(self.embed(ids), dim=-1)
        for block in self.prelude:
            h_in = block(h_in)
        state = h_in
        for i in range(1, loops + 1):
            progress = h_in.new_tensor([i / loops, loops / self.cfg.max_loops])
            scale, shift = self.cond(progress).chunk(2)
            r = F.normalize((state + h_in) * (1 + scale) + shift, dim=-1)
            for block in self.core:
                r = block(r)
            beta = torch.sigmoid(self.gate(torch.cat((state, r), dim=-1)))
            state = F.normalize(state + beta * (r - state), dim=-1)
        h = state
        for block in self.coda:
            h = block(h)
        n = ids.shape[1]
        pointer = self.ptr_q(h) @ self.ptr_k(h).transpose(1, 2) / h.shape[-1] ** 0.5
        future = torch.ones(n, n, dtype=torch.bool, device=ids.device).triu(1)
        pointer = pointer.masked_fill(future, float("-inf"))
        if lengths is None:
            lengths = torch.full((ids.shape[0],), n, device=ids.device)
        last = h[torch.arange(ids.shape[0], device=ids.device), lengths - 1]
        return TrunkOutput(self.lm(h), pointer, self.action(last), self.depth(last))


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
