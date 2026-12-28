"""Input block -> shared core run k times -> output block, with Dory 2.0 loop mechanics.

Equations (Dory 2.0, arXiv 2610.12582, Sections 3.1 and 3.3; see docs in the report):
  h_in = I(x)                                  input block, unconditioned, s_0 = h_in
  s~_i = s_{i-1} + h_in                        core input (normalized here, see differences)
  r_i  = R(s~_i; c_i)                          shared core, conditioned on c_i
  beta_i = sigmoid(W_b s~_i + b_b) * softplus(gamma)     per token, per channel
  s_i  = s_{i-1} + (pi_i + g_exit(c_i)) * beta_i * (r_i - s_{i-1}),   pi_1 = 1, pi_{i>1} = 0
  logits = LM(O(s_k; c_k))                     output block, conditioned on c_k
  c_i = MLP([phi(i/k); phi(k/K)])              loop conditioning, shared by all core layers

Conditioned layers use the paper's forms: x~ = (1 + lam(c)) * norm(x) + mu(c);
x^ = x~ + A(g(c) * B x~) (low-rank); y = x + (1 + omega(c)) * f(x^).
All conditioning heads are zero-initialised, so at init the conditioning is the identity,
and the exit factor is zero on loops after the first. Consequence at init: the logits are the
same for every k.

The non-looped control (looped=False, conditioned=False) is a plain stack: prelude, core
blocks once each, coda. It is built with the same blocks so the parameter count can be matched.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from torch.utils.checkpoint import checkpoint as torch_checkpoint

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
    max_positions: int = 2048
    logit_init: float = 10.0
    looped: bool = True
    conditioned: bool = True
    cond_dim: int = 256
    cond_embed: int = 16
    lowrank: int = 16


def _sinusoid(x: Tensor, freqs: Tensor) -> Tensor:
    """phi(x): sin and cos of x times geometric frequencies. x is a 0-d or 1-d tensor."""
    angles = x.reshape(-1, 1) * freqs[None]
    return torch.cat((angles.sin(), angles.cos()), dim=-1).reshape(-1)


class Block(nn.Module):
    """Causal attention and SwiGLU, unit-norm residual stream (nGPT style).

    With `conditioned`, the block also has the zero-initialised heads of Dory 2.0
    Section 3.3: scale/shift on its input, a gated low-rank correction, and output scaling.
    """

    def __init__(self, cfg: TrunkConfig, conditioned: bool) -> None:
        super().__init__()
        d = cfg.dim
        self.heads = cfg.heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(2 * d, d, bias=False)
        self.alpha_attn = nn.Parameter(torch.full((d,), 0.2))
        self.alpha_mlp = nn.Parameter(torch.full((d,), 0.2))
        self.conditioned = conditioned
        if conditioned:
            self.mod = nn.Linear(cfg.cond_dim, 2 * d)               # lam(c), mu(c)
            self.lr_down = nn.Linear(d, cfg.lowrank, bias=False)    # B
            self.lr_gate = nn.Linear(cfg.cond_dim, cfg.lowrank)     # g(c)
            self.lr_up = nn.Linear(cfg.lowrank, d, bias=False)      # A
            self.out_scale = nn.Linear(cfg.cond_dim, d)             # omega(c)
            for layer in (self.mod, self.lr_gate, self.lr_up, self.out_scale):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias) if layer.bias is not None else None

    def forward(self, h: Tensor, c: Tensor | None = None,
                past: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """h: (batch, m, dim). `past` holds keys and values of earlier positions for
        incremental decoding; with past=None this is the ordinary causal forward."""
        b, m, d = h.shape
        x = h
        if self.conditioned and c is not None:
            lam, mu = self.mod(c).chunk(2)
            x = F.normalize((1 + lam) * h + mu, dim=-1)
            x = x + self.lr_up(self.lr_gate(c) * self.lr_down(x))
        q, k, v = (t.view(b, m, self.heads, d // self.heads).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        if past is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            kv = (k, v)
        else:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
            p = k.shape[2] - m
            allowed = torch.ones(m, p + m, dtype=torch.bool, device=h.device).tril(diagonal=p)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            kv = (k, v)
        a = F.normalize(self.out(a.transpose(1, 2).reshape(b, m, d)), dim=-1)
        if self.conditioned and c is not None:
            a = a * (1 + self.out_scale(c))
        h = F.normalize(h + self.alpha_attn * (a - h), dim=-1)
        gate, value = self.up(h).chunk(2, dim=-1)
        mlp = F.normalize(self.down(F.silu(gate) * value), dim=-1)
        if self.conditioned and c is not None:
            mlp = mlp * (1 + self.out_scale(c))
        return F.normalize(h + self.alpha_mlp * (mlp - h), dim=-1), kv


@dataclass
class TrunkOutput:
    logits: Tensor    # (batch, seq, vocab): grammar-constrained decoding
    pointer: Tensor   # (batch, seq, seq): copy from an earlier position
    action: Tensor    # (batch, len(ACTIONS)) from the last real token
    depth: Tensor     # (batch, max_loops)


@dataclass
class DecodeCache:
    """Keys and values per block. Core entries are keyed by (loop, block index)."""

    length: int = 0
    prelude: list | None = None
    core: dict | None = None
    coda: list | None = None


class LoopedTrunk(nn.Module):
    def __init__(self, cfg: TrunkConfig = TrunkConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.embed = nn.Embedding(cfg.vocab, d)
        self.pos = nn.Embedding(cfg.max_positions, d)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(float(cfg.logit_init)))
        self.prelude = nn.ModuleList(Block(cfg, conditioned=False) for _ in range(cfg.prelude))
        cond_here = cfg.looped and cfg.conditioned
        self.core = nn.ModuleList(Block(cfg, conditioned=cond_here) for _ in range(cfg.core))
        self.coda = nn.ModuleList(Block(cfg, conditioned=cond_here) for _ in range(cfg.coda))
        if cfg.looped:
            # Adaptive-delta gate: W_b and gamma zero-initialised (Dory 2.0 Section 3.1).
            self.w_beta = nn.Linear(d, d)
            nn.init.zeros_(self.w_beta.weight)
            nn.init.zeros_(self.w_beta.bias)
            self.gamma = nn.Parameter(torch.zeros(d))
        if cfg.looped and cfg.conditioned:
            e = cfg.cond_embed
            self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(e // 2, dtype=torch.float32))
            self.cond_mlp = nn.Sequential(nn.Linear(2 * e, cfg.cond_dim), nn.SiLU(),
                                          nn.Linear(cfg.cond_dim, cfg.cond_dim))
            # Loop exit gate g_exit(c): zero-initialised, so loops after the first are no-ops.
            self.g_exit = nn.Linear(cfg.cond_dim, d)
            nn.init.zeros_(self.g_exit.weight)
            nn.init.zeros_(self.g_exit.bias)
        # Recompute each loop iteration in the backward pass (training memory, not accuracy).
        self.grad_ckpt = False
        self.lm = nn.Linear(d, cfg.vocab, bias=False)
        self.ptr_q = nn.Linear(d, d, bias=False)
        self.ptr_k = nn.Linear(d, d, bias=False)
        self.action = nn.Linear(d, len(ACTIONS))
        self.depth = nn.Linear(d, cfg.max_loops)

    def cond_vector(self, i: int, k: int) -> Tensor:
        """c_i = MLP([phi(i/k); phi(k/K)]) as in Dory 2.0."""
        tau = torch.tensor([i / k], device=self.freqs.device)
        kap = torch.tensor([k / self.cfg.max_loops], device=self.freqs.device)
        return self.cond_mlp(torch.cat((_sinusoid(tau, self.freqs), _sinusoid(kap, self.freqs))))

    def _core_step(self, i: int, k: int, s: Tensor, h_in: Tensor, c: Tensor | None,
                   past_core: dict | None, new_kv: dict | None) -> Tensor:
        x = F.normalize(s + h_in, dim=-1)                    # s~_i
        r = x
        for j, block in enumerate(self.core):
            past = past_core[(i, j)] if past_core is not None else None
            r, kv = block(r, c, past)
            if new_kv is not None:
                new_kv[(i, j)] = kv
        beta = torch.sigmoid(self.w_beta(x)) * F.softplus(self.gamma)
        factor = (1.0 if i == 1 else 0.0) + self.g_exit(c) if c is not None else (
            1.0 if i == 1 else 0.0)
        return s + factor * beta * (r - s)

    def _run(self, h_in: Tensor, loops: int, past: DecodeCache | None,
             new: DecodeCache | None) -> Tensor:
        cfg = self.cfg
        if not cfg.looped:
            h = h_in
            for j, block in enumerate(self.core):
                p = past.core[(0, j)] if past is not None else None
                h, kv = block(h, None, p)
                if new is not None:
                    new.core[(0, j)] = kv
            for j, block in enumerate(self.coda):
                p = past.coda[j] if past is not None else None
                h, kv = block(h, None, p)
                if new is not None:
                    new.coda[j] = kv
            return h
        s = h_in
        for i in range(1, loops + 1):
            c = self.cond_vector(i, loops) if cfg.conditioned else None
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                s = torch_checkpoint(self._core_step, i, loops, s, h_in, c, None, None,
                                     use_reentrant=False)
            else:
                s = self._core_step(i, loops, s, h_in, c, past.core if past is not None else None,
                                    new.core if new is not None else None)
        c_k = self.cond_vector(loops, loops) if cfg.conditioned else None
        h = s
        for j, block in enumerate(self.coda):
            p = past.coda[j] if past is not None else None
            h, kv = block(h, c_k, p)
            if new is not None:
                new.coda[j] = kv
        return h

    def _embed(self, ids: Tensor, start: int) -> Tensor:
        m = ids.shape[1]
        if start + m > self.cfg.max_positions:
            raise ValueError(f"sequence length {start + m} exceeds max_positions {self.cfg.max_positions}")
        positions = torch.arange(start, start + m, device=ids.device)
        return F.normalize(self.embed(ids) + self.pos(positions)[None], dim=-1)

    def forward(self, ids: Tensor, loops: int = 1,
                lengths: Tensor | None = None) -> TrunkOutput:
        if not 1 <= loops <= self.cfg.max_loops:
            raise ValueError(f"loops must be in 1..{self.cfg.max_loops}")
        if not self.cfg.looped:
            loops = 1
        h_in = self._embed(ids, 0)
        h_in = self._prelude(h_in)
        h = self._run(h_in, loops, None, None)
        logits = self.lm(h) * self.logit_scale
        n = ids.shape[1]
        pointer = self.ptr_q(h) @ self.ptr_k(h).transpose(1, 2) / h.shape[-1] ** 0.5
        future = torch.ones(n, n, dtype=torch.bool, device=ids.device).triu(1)
        pointer = pointer.masked_fill(future, float("-inf"))
        if lengths is None:
            lengths = torch.full((ids.shape[0],), n, device=ids.device)
        last = h[torch.arange(ids.shape[0], device=ids.device), lengths - 1]
        return TrunkOutput(logits, pointer, self.action(last), self.depth(last))

    def _prelude(self, h: Tensor) -> Tensor:
        for block in self.prelude:
            h, _ = block(h)
        return h


def extend(model: LoopedTrunk, ids: Tensor, cache: DecodeCache | None, loops: int
           ) -> tuple[Tensor, DecodeCache]:
    """Logits for new positions `ids` (batch, m) given the cache of earlier positions.

    Every stage is causal per position, so this matches `forward` on the whole prefix
    (checked in tests). Keys and values are cached per block and per loop, so the prefix
    is not recomputed. The cache is for one loop count: decoding at k loops uses k throughout.
    """
    cfg = model.cfg
    if not 1 <= loops <= cfg.max_loops:
        raise ValueError(f"loops must be in 1..{cfg.max_loops}")
    if not cfg.looped:
        loops = 1
    if cache is None:
        cache = DecodeCache(0, [None] * len(model.prelude), {}, [None] * len(model.coda))
        for i in range(1, loops + 1):
            for j in range(len(model.core)):
                cache.core[(i, j)] = None
        if not cfg.looped:
            cache.core = {(0, j): None for j in range(len(model.core))}
    h_in = model._embed(ids, cache.length)
    prelude_kv = []
    for block, past in zip(model.prelude, cache.prelude):
        h_in, kv = block(h_in, None, past)
        prelude_kv.append(kv)
    new = DecodeCache(cache.length + ids.shape[1], prelude_kv, {}, [None] * len(model.coda))
    h = model._run(h_in, loops, cache, new)
    logits = model.lm(h) * model.logit_scale
    return logits, new


def parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
