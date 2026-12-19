"""Learned organ-value injectors for the Rebar core.

Three conditioning paths, one memory encoder, one frozen base:

    prefix   memory tokens are prepended as continuous embeddings
    gated    a pooled memory vector is added to every byte embedding
    cross    every block gets a cross-attention sublayer over memory tokens

``cross_copy`` is ``cross`` plus a pointer head: at the last block the hidden
state scores the memory byte positions and the winning byte embeddings are
added back, so an exact value can be copied rather than re-synthesised.

The base arm is frozen. Everything trainable lives here: the memory encoder
(two transformer layers + a resampler), the injectors, and optional LoRA on
the base linears so a new output habit can be learned at all. The LoRA is
shared by every variant including the prompt-only baseline, so the comparison
is the context pathway, not the capacity.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- low-rank adaptation ----------------------------------------------

class LoRALinear(nn.Module):
    def __init__(self, base, r=4):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T) @ self.B.T


def install_lora(model, r=4):
    """Low-rank updates on the attention and MLP projections of every block."""
    for blk in model.blocks:
        blk.qkv = LoRALinear(blk.qkv, r)
        blk.out = LoRALinear(blk.out, r)
        if hasattr(blk.mlp, "w1"):
            blk.mlp.w1 = LoRALinear(blk.mlp.w1, r)
            blk.mlp.w2 = LoRALinear(blk.mlp.w2, r)


# ---- memory encoder ----------------------------------------------------

class MemEncoder(nn.Module):
    """Organ payload bytes -> token states -> M resampled memory vectors.

    The byte embedding is the base arm's own (frozen), so memory and decoder
    share one alphabet. Type and position embeddings are learned; the two
    transformer layers are bidirectional over the payload.
    """

    def __init__(self, d, emb, m=16, layers=2, heads=4):
        super().__init__()
        self.emb = emb
        self.m = m
        self.type_emb = nn.Embedding(4, d)   # 0 pad, 1 context byte, 2 sep, 3 query
        self.pos = nn.Embedding(1024, d)
        enc = nn.TransformerEncoderLayer(
            d, heads, 2 * d, batch_first=True, norm_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.q = nn.Parameter(torch.randn(m, d) * 0.02)
        self.res = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, ids, mask):
        B, L = ids.shape
        pos = torch.arange(L, device=ids.device)[None]
        # a payload longer than the learned position table is clamped, not
        # crashed: LME evidence sessions run past the table even at a 1.8 KB
        # budget.
        pos = pos.clamp_max(self.pos.weight.shape[0] - 1)
        x = self.emb(ids) + self.type_emb(torch.ones_like(ids)) + self.pos(pos)
        x = self.enc(x, src_key_padding_mask=~mask)
        q = self.q[None].expand(B, -1, -1)
        mem, _ = self.res(q, x, x, key_padding_mask=~mask)
        return self.norm(mem), x


# ---- injectors ---------------------------------------------------------

class CrossFusion(nn.Module):
    """Cross-attention from decoder hidden states to memory tokens."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(d))
        nn.init.zeros_(self.o.weight)

    def forward(self, x, mem, mask=None):
        B, T, _ = x.shape
        M = mem.shape[1]
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(mem).view(B, M, self.h, self.hd).transpose(1, 2)
        v = self.v(mem).view(B, M, self.h, self.hd).transpose(1, 2)
        am = None
        if mask is not None:
            am = mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=am)
        y = self.o(y.transpose(1, 2).reshape(B, T, -1))
        return x + torch.tanh(self.gate)[None, None, :] * y


class GatedFusion(nn.Module):
    """A pooled organ vector added to every byte embedding, gated."""

    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.proj.weight)

    def forward(self, x, mem):
        pooled = mem.mean(1)
        return x + torch.tanh(self.gate) * self.proj(pooled)[:, None, :]


class CopyHead(nn.Module):
    """Pointer over memory byte positions, added at the hidden-state level.

    The base head is tied to the byte embedding, so adding a weighted mixture
    of the context's byte embeddings to the hidden state is exactly a copy
    distribution over the bytes the organ supplied.
    """

    def __init__(self, d, emb, heads=4):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.emb = emb
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, tok_states, ctx_ids, ctx_mask):
        B, T, _ = x.shape
        L = tok_states.shape[1]
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(tok_states).view(B, L, self.h, self.hd).transpose(1, 2)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        s = s.masked_fill(~ctx_mask[:, None, None, :], float("-inf"))
        p = s.softmax(-1).mean(1)                     # (B, T, L)
        # pointer-generator convention (the same one the arm's own pointer
        # head uses): the attended position supplies the byte that FOLLOWS
        # it. That one-position shift is what turns "find the key" into
        # "emit its value" without needing a second matching layer.
        nxt = torch.zeros_like(ctx_ids)
        nxt[:, :-1] = ctx_ids[:, 1:]
        nxt_mask = torch.zeros_like(ctx_mask)
        nxt_mask[:, :-1] = ctx_mask[:, 1:]
        p = p * nxt_mask[:, None, :]
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-6)
        copy = p @ self.emb(nxt)                      # (B, T, d)
        return x + torch.tanh(self.gate) * copy


# ---- the assembled adapter --------------------------------------------

class FusionAdapter(nn.Module):
    """Owns every trainable parameter of the experiment.

    mode: prompt | prompt_copy | prefix | gated | cross | cross_copy

    prompt_copy is the fair prompt-side control for cross_copy: the same
    pointer head, but over the tokens already in the sequence instead of over
    injected memory.
    """

    def __init__(self, base, mode="cross", m=16, enc_layers=2, lora_r=0,
                 cross_layers=None, copy_head=False):
        super().__init__()
        self.base = base
        self.mode = mode
        self.m = m
        self.mem = None
        self.tok_states = None
        self.ctx_ids = None
        self.ctx_mask = None
        if mode not in ("prompt", "prompt_copy"):
            self.enc = MemEncoder(base.d, base.emb, m=m, layers=enc_layers)
        self.cross = nn.ModuleList()
        self.gated = None
        self.copy = None
        if mode in ("cross", "cross_copy"):
            idx = cross_layers or list(range(len(base.blocks)))
            self.cross_idx = list(idx)
            for _ in self.cross_idx:
                self.cross.append(CrossFusion(base.d))
            for i in self.cross_idx:
                self._wrap_block(i)
            if copy_head or mode == "cross_copy":
                self.copy = CopyHead(base.d, base.emb)
                self._wrap_copy(self.cross_idx[-1])
        elif mode == "gated":
            self.gated = GatedFusion(base.d)
        if mode == "prompt_copy":
            self.copy = CopyHead(base.d, base.emb)
            self._wrap_copy(len(base.blocks) - 1)
        if lora_r:
            install_lora(base, lora_r)

    # -- block hooks -----------------------------------------------------

    def _wrap_block(self, i):
        blk = self.base.blocks[i]
        orig = blk.forward
        slot = self.cross_idx.index(i)
        adapter = self

        def forward(*a, __orig=orig, __slot=slot, **kw):
            out = __orig(*a, **kw)
            x = out[0]
            if adapter.mem is not None:
                x = adapter.cross[__slot](x, adapter.mem)
            return (x,) + out[1:]

        blk.forward = forward

    def _wrap_copy(self, i):
        blk = self.base.blocks[i]
        prev = blk.forward
        adapter = self

        def forward(*a, **kw):
            out = prev(*a, **kw)
            x = out[0]
            if adapter.tok_states is not None:
                x = adapter.copy(x, adapter.tok_states,
                                 adapter.ctx_ids, adapter.ctx_mask)
            return (x,) + out[1:]

        blk.forward = forward

    # -- forward ---------------------------------------------------------

    def forward(self, ids, ctx_ids=None, ctx_mask=None, labels=None):
        base = self.base
        if self.mode == "prompt_copy":
            self.tok_states = base.emb(ids)
            self.ctx_ids = ids
            if ctx_mask is None:
                self.ctx_mask = torch.ones_like(ids, dtype=torch.bool)
            else:
                # the copy source is the organ context at the head of the
                # prompt, never the answer prefix the decoder is fed during
                # teacher forcing: unmasked, the head learns to repeat the
                # previous byte and greedy decoding collapses.
                pad = ids.shape[1] - ctx_mask.shape[1]
                self.ctx_mask = torch.nn.functional.pad(ctx_mask, (0, pad))
            logits, _ = base.forward(ids)
            return logits
        if self.mode == "prompt":
            logits, _ = base.forward(ids)
            return logits

        self.tok_states = None
        if self.enc is not None:
            mem, tok_states = self.enc(ctx_ids, ctx_mask)
            # cross-attention reads the encoder's token states, not the
            # resampled summary: a retrieval query needs the exact bytes at
            # their exact positions. The resampler is for the prefix/gated
            # paths, which must compress memory into a fixed budget.
            self.mem = (tok_states if self.mode in ("cross", "cross_copy")
                        else mem)
            if self.copy is not None:
                self.tok_states = tok_states
                self.ctx_ids, self.ctx_mask = ctx_ids, ctx_mask
        if self.mode == "prefix":
            B, T = ids.shape
            P = self.mem.shape[1]
            pre = torch.full((B, P), 32, dtype=ids.dtype, device=ids.device)
            ids2 = torch.cat([pre, ids], dim=1)
            emb = torch.cat([self.mem, base.emb(ids)], dim=1)
            logits, _ = base.forward(ids2, emb_override=emb)
            return logits[:, P:]
        if self.mode == "gated":
            emb = self.gated(base.emb(ids), self.mem)
            logits, _ = base.forward(ids, emb_override=emb)
            return logits
        # cross / cross_copy
        logits, _ = base.forward(ids)
        return logits


def trainable_params(module):
    return [p for p in module.parameters() if p.requires_grad]


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
