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

from weight_inject import WeightInjector

#: modes whose context pathway writes the model's weights instead of its
#: activations.  The key is the experiment's mode name, the value is the
#: injector kind in weight_inject.py (``wfilm`` avoids the residual FiLM).
WI_MODES = {"wi_bias": "bias", "wi_film": "film", "wi_svmod": "svmod",
            "wi_dynlora": "dynlora", "wi_fastw": "fastw",
            "wi_fastkv": "fastkv"}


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

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features


def install_lora(model, r=4):
    """Low-rank updates on the attention and MLP projections of every block."""
    def wrap(mod):
        return mod if isinstance(mod, LoRALinear) else LoRALinear(mod, r)

    for blk in model.blocks:
        blk.qkv = wrap(blk.qkv)
        blk.out = wrap(blk.out)
        if hasattr(blk.mlp, "w1"):
            blk.mlp.w1 = wrap(blk.mlp.w1)
            blk.mlp.w2 = wrap(blk.mlp.w2)


# ---- memory encoder ----------------------------------------------------

class MemEncoder(nn.Module):
    """Organ payload bytes -> token states -> M resampled memory vectors.

    The byte embedding is the base arm's own (frozen), so memory and decoder
    share one alphabet. Type and position embeddings are learned; the two
    transformer layers are bidirectional over the payload.
    """

    def __init__(self, d, emb, m=16, layers=2, heads=4, extra_res=0,
                 slot_types=0):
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
        # opt-in: more resampler rounds and typed slots.  Both default off so
        # the shipped variants keep their exact parameter shapes.
        self.extra = nn.ModuleList(
            [nn.MultiheadAttention(d, heads, batch_first=True)
             for _ in range(extra_res)]) if extra_res else None
        self.extra_norm = nn.ModuleList(
            [nn.LayerNorm(d) for _ in range(extra_res)]) if extra_res else None
        self.slot_type = nn.Embedding(slot_types, d) if slot_types else None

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
        if self.slot_type is not None:
            st = torch.arange(self.m, device=ids.device) \
                % self.slot_type.num_embeddings
            q = q + self.slot_type(st)[None]
        mem, _ = self.res(q, x, x, key_padding_mask=~mask)
        mem = self.norm(mem)
        if self.extra is not None:
            for att, norm in zip(self.extra, self.extra_norm):
                mem = norm(mem + att(mem, x, x, key_padding_mask=~mask)[0])
        return mem, x


class ReconDecoder(nn.Module):
    """Read the payload back out of the resampled memory tokens.

    This is the auxiliary objective of the compression family (Gist tokens,
    AutoCompressor, ICAE): a summary that cannot reconstruct what it saw is a
    lossy index, and the task loss alone never says which byte was dropped.
    The query is a *position* embedding only, never the target byte, so the
    decoder cannot copy its way to a low loss; the readout is the frozen byte
    embedding, so the head adds no second alphabet.
    """

    def __init__(self, d, emb, max_pos=1024, heads=4):
        super().__init__()
        self.emb = emb
        self.pos = nn.Embedding(max_pos, d)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(),
                               nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)

    def forward(self, mem, ctx_ids, ctx_mask):
        B, L = ctx_ids.shape
        pos = torch.arange(L, device=ctx_ids.device)
        pos = pos.clamp_max(self.pos.weight.shape[0] - 1)
        q = self.pos(pos)[None].expand(B, -1, -1)
        y, _ = self.cross(q, mem, mem)
        y = self.norm1(q + y)
        y = self.norm2(y + self.ff(y))
        logits = F.linear(y, self.emb.weight)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                            ctx_ids.reshape(-1), reduction="none")
        keep = ctx_mask.reshape(-1)
        return ce[keep].mean()


# ---- injectors ---------------------------------------------------------

class CrossFusion(nn.Module):
    """Cross-attention from decoder hidden states to memory tokens."""

    def __init__(self, d, heads=4, rank=0, qk_norm=False, zero_o=True):
        super().__init__()
        self.dim = rank or d
        self.h = heads
        self.hd = self.dim // heads
        assert self.hd * heads == self.dim, (rank, heads)
        self.q = nn.Linear(d, self.dim, bias=False)
        self.k = nn.Linear(d, self.dim, bias=False)
        self.v = nn.Linear(d, self.dim, bias=False)
        self.o = nn.Linear(self.dim, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(d))
        # QK-norm (2010.04245): the cosine score keeps a tiny frozen arm's
        # attention logits from being dominated by hidden-state norm, which is
        # the failure the arm's own pointer head documents.
        self.qk_norm = qk_norm
        self.temp = nn.Parameter(torch.tensor(1.0)) if qk_norm else None
        if zero_o:
            nn.init.zeros_(self.o.weight)
        else:
            # opt-in fix: with both the output projection and the gate at zero
            # the gate's gradient is zero too (dL/dgate = dL/dy * y, y = 0), so
            # the shipped CrossFusion could never open.  A small random output
            # projection keeps the adapter at the base (gate is still zero)
            # while giving the gate a non-zero gradient on the first step.
            nn.init.normal_(self.o.weight, std=0.02)

    def forward(self, x, mem, mask=None):
        B, T, _ = x.shape
        M = mem.shape[1]
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(mem).view(B, M, self.h, self.hd).transpose(1, 2)
        v = self.v(mem).view(B, M, self.h, self.hd).transpose(1, 2)
        if self.qk_norm:
            q = F.normalize(q, dim=-1) * self.temp
            k = F.normalize(k, dim=-1)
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
        #: the last pointer distribution (B, T, L), kept for the auxiliary
        #: pointer loss that teaches the head where the answer is.
        self.last_p = None

    def forward(self, x, tok_states, ctx_ids, ctx_mask, return_ptr=False):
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
        if return_ptr:
            return p
        self.last_p = p if self.training else None
        copy = p @ self.emb(nxt)                      # (B, T, d)
        return x + torch.tanh(self.gate) * copy


# ---- residual-stream and weight-space injectors ------------------------

class FiLM(nn.Module):
    """Per-layer feature-wise modulation from the pooled memory vector.

    One shared generator produces (scale, shift) and a per-layer offset and
    gate let each block disagree with the others. The gate starts closed, so
    the untrained adapter is the base arm bit for bit; the generator is
    zero-initialised as well, but the per-layer offset is not, so the gate
    receives a non-zero gradient on the first step instead of sitting on a
    saddle where both factors are zero.
    """

    def __init__(self, d, layers):
        super().__init__()
        self.gen = nn.Linear(d, 2 * d)
        nn.init.zeros_(self.gen.weight)
        nn.init.zeros_(self.gen.bias)
        self.offset = nn.Parameter(torch.randn(layers, 2 * d) * 0.02)
        self.gate = nn.Parameter(torch.zeros(layers))

    def forward(self, x, mem, layer):
        pooled = mem.mean(1)
        s, b = (self.gen(pooled) + self.offset[layer]).chunk(2, dim=-1)
        g = torch.tanh(self.gate[layer])
        return x + g * (x * torch.tanh(s)[:, None, :] + torch.tanh(b)[:, None, :])


class Steer(nn.Module):
    """Per-layer residual steering vector generated from the memory.

    A layer-specific linear map turns the pooled memory into one direction
    added to every position of that block's residual stream. The projection
    is random-initialised and the gate is closed: the gate's gradient is
    non-zero from step one, which is the difference between a steering vector
    that can open and a zero-initialised pair that cannot.
    """

    def __init__(self, d, layers):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        for lin in self.proj:
            nn.init.normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)
        self.gate = nn.Parameter(torch.zeros(layers))

    def forward(self, x, mem, layer):
        v = self.proj[layer](mem.mean(1))
        return x + torch.tanh(self.gate[layer]) * v[:, None, :]


class DynLowRank(nn.Module):
    """A linear layer plus a memory-generated low-rank weight delta.

    The delta lives in a learned rank-r subspace (in_basis, out_basis) and the
    memory supplies the r singular-value scalars, so

        delta_W = out_basis^T diag(s(mem)) in_basis

    which is a genuine per-session weight change at rank r. s starts at zero,
    so the untrained adapter is exactly the base; dL/ds is non-zero because
    the bases are not zero, so the branch can leave zero (unlike a
    double-zero-init gate).
    """

    def __init__(self, base, d, rank, memref, din=None, dout=None):
        super().__init__()
        self.base = base
        din = din or d
        dout = dout or d
        # a plain holder, not the adapter itself: assigning an nn.Module here
        # would register it as a child and cycle the module tree.
        self.memref = memref
        self.in_basis = nn.Parameter(torch.randn(rank, din) * 0.02)
        self.out_basis = nn.Parameter(torch.randn(rank, dout) * 0.02)
        self.scale = nn.Linear(d, rank, bias=False)
        nn.init.zeros_(self.scale.weight)

    def forward(self, x):
        pooled = self.memref.mem.mean(1)
        s = self.scale(pooled)                  # (B, r)
        z = torch.einsum("btd,rd->btr", x, self.in_basis)
        delta = torch.einsum("btr,br,rd->btd", z, s, self.out_basis)
        return self.base(x) + delta


class _MemRef:
    """Shared slot so weight-space injectors can see the current memory."""

    mem = None


class MemRecon(nn.Module):
    """Reconstruct the organ payload from the resampled memory slots.

    The resampler has no pressure to keep its slots distinct: the decoder
    loss reaches it through a small gate, and the measured effect is
    collapse (pair cosine -> 1, effective rank ~2 of 64 slots).  A slot set
    that has lost the payload cannot reconstruct it, so this decoder is a
    direct pressure against that collapse.  It only runs during training and
    is dropped at inference; it never reads anything the encoder did not.
    """

    def __init__(self, d, heads=4, layers=1, max_len=1024):
        super().__init__()
        self.pos = nn.Embedding(max_len, d)
        self.max_len = max_len
        dec = nn.TransformerDecoderLayer(
            d, heads, 2 * d, batch_first=True, norm_first=True, dropout=0.0)
        self.dec = nn.TransformerDecoder(dec, layers)
        self.out = nn.Linear(d, 260, bias=False)

    def forward(self, mem, target):
        B, L = target.shape
        pos = torch.arange(L, device=target.device).clamp_max(self.max_len - 1)
        q = self.pos(pos)[None].expand(B, -1, -1)
        return self.out(self.dec(q, mem))


# ---- the assembled adapter --------------------------------------------

class FusionAdapter(nn.Module):
    """Owns every trainable parameter of the experiment.

    mode: prompt | prompt_copy | prefix | gated | cross | cross_copy |
          film | steer | lowrank | wi_bias | wi_film | wi_svmod |
          wi_dynlora | wi_fastw

    prompt_copy is the fair prompt-side control for cross_copy: the same
    pointer head, but over the tokens already in the sequence instead of over
    injected memory.
    """

    def __init__(self, base, mode="cross", m=16, enc_layers=2, lora_r=0,
                 cross_layers=None, copy_head=False, inject_layers=None,
                 delta_rank=8, delta_targets=("out", "w2"), wi_rank=4,
                 wi_targets=("qkv", "out", "w1", "w2"), wi_warmup=0,
                 wi_gen_rank=8, cross_rank=0, qk_norm=False,
                 recon_weight=0.0, distill_weight=0.0, distill_start=0,
                 distill_temp=2.0, cross_heads=4, zero_o=True, extra_res=0,
                 slot_types=0, recon_layers=0):
        super().__init__()
        self.base = base
        self.mode = mode
        self.distill_weight = float(distill_weight)
        self.distill_start = int(distill_start)
        self.distill_temp = float(distill_temp)
        self.m = m
        self.mem = None
        self.aux_loss = None
        self.recon_weight = float(recon_weight)
        self._memref = _MemRef()
        self.tok_states = None
        self.mem_res = None
        self.recon = None
        self.mem_recon = None
        self.recon_logits = self.recon_target = self.recon_mask = None
        self.ctx_ids = None
        self.ctx_mask = None
        if mode not in ("prompt", "prompt_copy"):
            self.enc = MemEncoder(base.d, base.emb, m=m, layers=enc_layers,
                                  extra_res=extra_res, slot_types=slot_types)
            if recon_layers:
                self.mem_recon = MemRecon(base.d, layers=recon_layers)
        self.recon = (ReconDecoder(base.d, base.emb)
                      if self.recon_weight > 0 else None)
        self.cross = nn.ModuleList()
        self.gated = None
        self.copy = None
        self.film = None
        self.steer = None
        self.winject = None
        # plain list, not a ModuleList: the wrapped linears already live in
        # base.blocks, and registering them twice would duplicate their
        # state-dict entries.
        self.deltas = []
        if lora_r:
            # first, so a weight-space injector wraps the LoRA linear rather
            # than the other way round (and so install_lora sees real
            # nn.Linear attributes).
            install_lora(base, lora_r)
        if mode in ("cross", "cross_copy"):
            idx = cross_layers or list(range(len(base.blocks)))
            self.cross_idx = list(idx)
            for _ in self.cross_idx:
                self.cross.append(CrossFusion(base.d, heads=cross_heads,
                                              rank=cross_rank,
                                              qk_norm=qk_norm, zero_o=zero_o))
            for i in self.cross_idx:
                self._wrap_block(i)
            if copy_head or mode == "cross_copy":
                self.copy = CopyHead(base.d, base.emb)
                self._wrap_copy(self.cross_idx[-1])
        elif mode == "gated":
            self.gated = GatedFusion(base.d)
        elif mode in ("film", "steer", "lowrank"):
            n = len(base.blocks)
            idx = list(inject_layers) if inject_layers else list(range(n))
            if mode == "film":
                self.film = FiLM(base.d, n)
                for i in idx:
                    self._wrap_residual(i, "film")
            elif mode == "steer":
                self.steer = Steer(base.d, n)
                for i in idx:
                    self._wrap_residual(i, "steer")
            else:
                for i in idx:
                    for target in delta_targets:
                        lin = getattr(base.blocks[i].mlp, target) \
                            if target == "w2" else getattr(base.blocks[i], target)
                        delta = DynLowRank(
                            lin, base.d, delta_rank, self._memref,
                            din=4 * base.d if target == "w2" else base.d,
                            dout=base.d)
                        if target == "w2":
                            base.blocks[i].mlp.w2 = delta
                        else:
                            setattr(base.blocks[i], target, delta)
                        self.deltas.append(delta)
        elif mode in WI_MODES:
            self.winject = WeightInjector(
                base, WI_MODES[mode], r=wi_rank, targets=tuple(wi_targets),
                gate_warmup=wi_warmup, gen_rank=wi_gen_rank)
        if mode == "prompt_copy":
            self.copy = CopyHead(base.d, base.emb)
            self._wrap_copy(len(base.blocks) - 1)

    def set_warm(self, step):
        """Release the weight delta over the first ``wi_warmup`` steps."""
        if self.winject is not None:
            self.winject.set_warm(step)

    def teacher_logits(self, ids, ctx_ids, ctx_mask):
        """The prompt form's logits, aligned position-for-position with ids.

        Row i is ``ctx_i + newline + ids_i``, so the logit at position
        ``len(ctx_i) + j`` predicts ``ids_i[j]``. The memory pathway is
        cleared for the call: the teacher is the plain-prompt baseline, not
        the student plus its own context twice. The LoRA stays installed, so
        the teacher has exactly the capacity the student has.
        """
        B, T = ids.shape
        lens = (ctx_mask.sum(1) if ctx_mask is not None
                else torch.full((B,), ctx_ids.shape[1], device=ids.device))
        rows = []
        for i in range(B):
            li = int(lens[i])
            rows.append(torch.cat([
                ctx_ids[i, :li],
                torch.full((1,), 10, dtype=ids.dtype, device=ids.device),
                ids[i]]))
        L = max(len(r) for r in rows)
        tids = torch.zeros((B, L), dtype=ids.dtype, device=ids.device)
        for i, r in enumerate(rows):
            tids[i, :len(r)] = r
        saved = (self.mem, self.tok_states, self.ctx_ids, self.ctx_mask)
        self.mem = self.tok_states = self.ctx_ids = self.ctx_mask = None
        if self.winject is not None:
            self.winject.clear_context()
        try:
            tlog, _ = self.base.forward(tids)
        finally:
            self.mem, self.tok_states, self.ctx_ids, self.ctx_mask = saved
        out = torch.zeros((B, T, tlog.shape[-1]), dtype=tlog.dtype,
                          device=tlog.device)
        for i in range(B):
            li = int(lens[i])
            out[i] = tlog[i, li:li + T]
        return out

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

    def _wrap_residual(self, i, kind):
        blk = self.base.blocks[i]
        orig = blk.forward
        adapter = self
        layer = i

        def forward(*a, __orig=orig, __layer=layer, **kw):
            out = __orig(*a, **kw)
            x = out[0]
            if adapter.mem is not None:
                if kind == "film":
                    x = adapter.film(x, adapter.mem, __layer)
                else:
                    x = adapter.steer(x, adapter.mem, __layer)
            return (x,) + out[1:]

        blk.forward = forward

    # -- forward ---------------------------------------------------------

    def forward(self, ids, ctx_ids=None, ctx_mask=None, labels=None,
                return_hidden=False):
        base = self.base
        self.aux_loss = None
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
            logits, _, hidden = base.forward(ids, return_hidden=True)
            return (logits, hidden) if return_hidden else logits
        if self.mode == "prompt":
            logits, _, hidden = base.forward(ids, return_hidden=True)
            return (logits, hidden) if return_hidden else logits

        self.tok_states = None
        self.recon_logits = self.recon_target = self.recon_mask = None
        if self.enc is not None:
            mem, tok_states = self.enc(ctx_ids, ctx_mask)
            self.mem_res = mem
            if self.mem_recon is not None and self.training:
                # the autoencoding loss is read by the training loop; keeping
                # it here means every mode that has a resampler gets it.
                self.recon_logits = self.mem_recon(mem, ctx_ids)
                self.recon_target = ctx_ids
                self.recon_mask = ctx_mask
            if self.recon is not None:
                self.aux_loss = self.recon(mem, ctx_ids, ctx_mask)
            # cross-attention reads the encoder's token states, not the
            # resampled summary: a retrieval query needs the exact bytes at
            # their exact positions. The resampler is for the prefix/gated
            # paths, which must compress memory into a fixed budget.
            self.mem = (tok_states if self.mode in ("cross", "cross_copy")
                        else mem)
            if self.copy is not None:
                self.tok_states = tok_states
                self.ctx_ids, self.ctx_mask = ctx_ids, ctx_mask
            self._memref.mem = self.mem
            if self.winject is not None:
                # one delta per request, written before the decoder runs
                self.winject.set_context(self.mem)
        if self.mode == "prefix":
            B, T = ids.shape
            P = self.mem.shape[1]
            pre = torch.full((B, P), 32, dtype=ids.dtype, device=ids.device)
            ids2 = torch.cat([pre, ids], dim=1)
            emb = torch.cat([self.mem, base.emb(ids)], dim=1)
            logits, _, hidden = base.forward(ids2, emb_override=emb,
                                             return_hidden=True)
            return (logits[:, P:], hidden[:, P:]) if return_hidden \
                else logits[:, P:]
        if self.mode == "gated":
            emb = self.gated(base.emb(ids), self.mem)
            logits, _, hidden = base.forward(ids, emb_override=emb,
                                             return_hidden=True)
            return (logits, hidden) if return_hidden else logits
        # cross / cross_copy / film / steer / lowrank / weight injection
        logits, _, hidden = base.forward(ids, return_hidden=True)
        return (logits, hidden) if return_hidden else logits

    def forward_prompt(self, ids, return_hidden=False):
        """The same adapter and LoRA with the context in the prompt instead.

        The injection hooks are switched off for this call (``mem`` and
        ``tok_states`` are None), so it is the matched prompt control: same
        base weights, same LoRA, same answer tokens.  Used as the teacher in
        the distillation losses.
        """
        keep_mem, keep_tok = self.mem, self.tok_states
        self.mem, self.tok_states = None, None
        try:
            logits, _, hidden = self.base.forward(ids, return_hidden=True)
        finally:
            self.mem, self.tok_states = keep_mem, keep_tok
        return (logits, hidden) if return_hidden else logits


def trainable_params(module):
    return [p for p in module.parameters() if p.requires_grad]


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
