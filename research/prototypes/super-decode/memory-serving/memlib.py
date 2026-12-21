"""Rebar-Memory PoC: pointer-copy n-gram memory + per-layer gated n-gram
embeddings on a byte-level transformer.

Active (learned) parameters live in the trunk, the per-layer gates and the
copy gate. Host tables (not active parameters) are:
  - exact n-gram continuation stores (top-j next bytes + counts), read by a
    pointer-copy head that adds a gated bonus to the pointed byte's logit,
  - learned per-layer n-gram embedding tables (PLE/Engram-style), reported
    separately as table bytes.

CPU only.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- ngram tables
class NgramTable:
    """One n-gram order as sorted hashed keys -> top-j next bytes + probs."""

    def __init__(self, n, keys, toks, probs, order=1 << 18, topj=8):
        self.n, self.order, self.topj = n, order, topj
        self.keys = np.asarray(keys, dtype=np.int64)
        self.toks = np.asarray(toks, dtype=np.int64)
        self.probs = np.asarray(probs, dtype=np.float32)
        self.keys_t = torch.from_numpy(self.keys)
        self.toks_t = torch.from_numpy(self.toks)
        self.probs_t = torch.from_numpy(self.probs)

    def to(self, device):
        self.keys_t = self.keys_t.to(device)
        self.toks_t = self.toks_t.to(device)
        self.probs_t = self.probs_t.to(device)
        return self

    @property
    def table_bytes(self):
        return self.keys.nbytes + self.toks.nbytes + self.probs.nbytes

    def key(self, data):
        n, N = self.n, len(data) - self.n
        k = np.zeros(max(N, 0), dtype=np.int64)
        for i in range(n):
            k = (k * 131 + data[i:i + N].astype(np.int64)) & (self.order - 1)
        return k

    def lookup(self, keys):
        """keys [B,T] int64 -> tok [B,T,j], prob [B,T,j] (miss = prob 0)."""
        idx = torch.searchsorted(self.keys_t, keys.reshape(-1))
        idx = idx.clamp(max=len(self.keys_t) - 1)
        hit = (self.keys_t[idx] == keys.reshape(-1)).reshape(*keys.shape, 1)
        tok = self.toks_t[idx].reshape(*keys.shape, self.topj) * hit.long()
        prob = self.probs_t[idx].reshape(*keys.shape, self.topj) * hit.float()
        return tok, prob

    def inject(self, prompt, topj=8):
        """Copy with prompt n-gram rows replaced by the prompt's exact counts
        (inference-time memory injection); other rows unchanged."""
        n = self.n
        if len(prompt) <= n:
            return self
        prompt = np.asarray(prompt, dtype=np.int64)
        ks = self.key(prompt)
        nxt = prompt[n:]
        pair = ks * 256 + nxt
        uniq, cnt = np.unique(pair, return_counts=True)
        k, b = uniq // 256, uniq % 256
        inv = np.unique(k, return_inverse=True)[1]
        tot = np.bincount(inv, weights=cnt)
        o = np.lexsort((-cnt, k))
        k_s, b_s, c_s = k[o], b[o], cnt[o]
        rank = np.arange(len(k_s)) - np.searchsorted(k_s, k_s, side="left")
        keep = rank < topj
        k_s, b_s, c_s = k_s[keep], b_s[keep], c_s[keep]
        inv_g = np.unique(k_s, return_inverse=True)[1]
        p_s = (c_s / tot[inv_g]).astype(np.float32)
        # dense [nkeys, topj] rows for the prompt, then prompt rows win
        keys_u = np.unique(k_s)
        row = np.searchsorted(keys_u, k_s)
        tok_mat = np.zeros((len(keys_u), self.topj), dtype=np.int64)
        prob_mat = np.zeros((len(keys_u), self.topj), dtype=np.float32)
        tok_mat[row, rank[keep]] = b_s
        prob_mat[row, rank[keep]] = p_s
        keys = np.concatenate([self.keys, keys_u])
        toks = np.concatenate([self.toks, tok_mat])
        probs = np.concatenate([self.probs, prob_mat])
        o = np.argsort(keys, kind="stable")          # prompt rows are last
        keys, toks, probs = keys[o], toks[o], probs[o]
        _, idx = np.unique(keys[::-1], return_index=True)
        keep = np.sort(len(keys) - 1 - idx)
        return NgramTable(n, keys[keep], toks[keep], probs[keep], self.order, self.topj)


def build_counts(data, ns=(2, 3), order=1 << 18, topj=8):
    data = np.asarray(data, dtype=np.int64)
    tables = {}
    for n in ns:
        if len(data) <= n:
            continue
        N = len(data) - n
        k = np.zeros(N, dtype=np.int64)
        for i in range(n):
            k = (k * 131 + data[i:i + N]) & (order - 1)
        nxt = data[n:n + N]
        pair = k * 256 + nxt
        uniq, cnt = np.unique(pair, return_counts=True)
        kk, bb = uniq // 256, uniq % 256
        inv = np.unique(kk, return_inverse=True)[1]
        tot = np.bincount(inv, weights=cnt)
        o = np.lexsort((-cnt, kk))
        k_s, b_s, c_s = kk[o], bb[o], cnt[o]
        rank = np.arange(len(k_s)) - np.searchsorted(k_s, k_s, side="left")
        keep = rank < topj
        k_s, b_s, c_s = k_s[keep], b_s[keep], c_s[keep]
        inv_g = np.unique(k_s, return_inverse=True)[1]
        p_s = (c_s / tot[inv_g]).astype(np.float32)
        keys_u = np.unique(k_s)
        row = np.searchsorted(keys_u, k_s)
        tok_mat = np.zeros((len(keys_u), topj), dtype=np.int64)
        prob_mat = np.zeros((len(keys_u), topj), dtype=np.float32)
        tok_mat[row, rank[keep]] = b_s
        prob_mat[row, rank[keep]] = p_s
        tables[n] = NgramTable(n, keys_u, tok_mat, prob_mat, order, topj)
    return tables


# ---------------------------------------------------------------------- trunk
def rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, mlp):
        super().__init__()
        self.h, self.dh, self.d = heads, d // heads, d
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Linear(mlp, d))

    def attn(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d, -1)
        q, k, v = (t.view(B, T, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        c, s = cos[..., :self.dh // 2], sin[..., :self.dh // 2]
        q, k = rope(q, c, s), rope(k, c, s)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(o.transpose(1, 2).reshape(B, T, -1))

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        return x + self.mlp(self.ln2(x))


class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.relu(x) ** 2


class MoE(nn.Module):
    """Fine-grained routed experts + a wide shared expert, top-1."""

    def __init__(self, d, hidden, n_exp=4, shared_mult=2):
        super().__init__()
        self.n_exp = n_exp
        self.router = nn.Linear(d, n_exp, bias=False)
        self.shared = nn.Sequential(nn.Linear(d, shared_mult * hidden), SquaredReLU(),
                                    nn.Linear(shared_mult * hidden, d))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hidden), SquaredReLU(), nn.Linear(hidden, d))
            for _ in range(n_exp)])

    def forward(self, x):
        shape = x.shape
        xf = x.reshape(-1, shape[-1])
        out = self.shared(xf)
        probs = torch.softmax(self.router(xf), -1)
        top = probs.argmax(-1)
        for e, exp in enumerate(self.experts):
            idx = (top == e).nonzero(as_tuple=True)[0]
            if len(idx):
                out = out.index_add(0, idx, exp(xf[idx]) * probs[idx, e:e + 1])
        return out.reshape(shape)


class Mamba2(nn.Module):
    """Mamba-2-style selective SSM block (scalar decay per head, sequential)."""

    def __init__(self, d, expand=2, d_state=16, headdim=64, conv=4):
        super().__init__()
        self.d, self.di, self.ns = d, expand * d, d_state
        self.nh = max(1, self.di // headdim)
        self.hd = self.di // self.nh
        self.norm = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * self.di + 2 * d_state + self.nh)
        self.conv = nn.Conv1d(self.di, self.di, conv, groups=self.di, padding=conv - 1)
        self.dt_bias = nn.Parameter(torch.zeros(self.nh))
        self.A_log = nn.Parameter(torch.zeros(self.nh))
        self.D = nn.Parameter(torch.ones(self.di))
        self.out_proj = nn.Linear(self.di, d)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.in_proj(self.norm(x))
        xs, z = q[..., :self.di], q[..., self.di:2 * self.di]
        bs = q[..., 2 * self.di:2 * self.di + self.ns]
        cs = q[..., 2 * self.di + self.ns:2 * self.di + 2 * self.ns]
        dt = F.softplus(q[..., 2 * self.di + 2 * self.ns:] + self.dt_bias)   # [B,T,nh]
        xs = F.silu(self.conv(xs.transpose(1, 2))[..., :T].transpose(1, 2))
        xs = xs.view(B, T, self.nh, self.hd)
        dt = dt.unsqueeze(-1) * torch.exp(self.A_log).view(1, 1, self.nh, 1)   # [B,T,nh,1]
        decay = torch.exp(-dt)
        h = torch.zeros(B, self.nh, self.hd, self.ns, device=x.device)
        ys = []
        for t in range(T):
            h = h * decay[:, t].unsqueeze(-1) + xs[:, t].unsqueeze(-1) * bs[:, t].unsqueeze(1).unsqueeze(1) * dt[:, t].unsqueeze(-1)
            ys.append((h * cs[:, t].unsqueeze(1).unsqueeze(1)).sum(-1))
        y = torch.stack(ys, 1).reshape(B, T, self.di) * F.silu(z)
        return self.out_proj(y + self.D * xs.reshape(B, T, self.di))


class MemoryLM(nn.Module):
    def __init__(self, d=192, layers=4, heads=4, ctx=128, mlp=None,
                 mem_kind="none", ns=(2, 3), order=1 << 16, topj=8, d_e=16,
                 tables=None, copy_bonus=4.0, layer_types=None, use_moe=False,
                 n_exp=4, moe_hidden=None, gate_scalar=False, copy_mode="always"):
        super().__init__()
        mlp = mlp or 4 * d
        self.d, self.ctx, self.mem_kind = d, ctx, mem_kind
        self.ns, self.order, self.topj, self.d_e = tuple(ns), order, topj, d_e
        self.copy_bonus = copy_bonus
        self.copy_mode = copy_mode
        self.tables = tables or {}
        self.use_copy = mem_kind in ("copy", "both")
        self.use_ple = mem_kind in ("ple", "both")
        self.layer_types = layer_types or ["attn"] * layers
        self.use_moe, self.n_exp = use_moe, n_exp
        self.embed = nn.Embedding(256, d)
        self.blocks = nn.ModuleList([
            Block(d, heads, mlp) if lt == "attn" else Mamba2(d)
            for lt in self.layer_types])
        if use_moe:
            self.moe = nn.ModuleList([MoE(d, moe_hidden or mlp // 2, n_exp)
                                      for _ in range(len(self.layer_types))])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.embed.weight
        if self.use_ple:
            self.ple = nn.ModuleList([nn.Embedding(order, d_e) for _ in ns])
            self.ple_proj = nn.ModuleList([nn.Linear(d_e, d) for _ in ns])
            self.gate = nn.ModuleList([nn.Linear(d, 1 if gate_scalar else d)
                                      for _ in range(layers)])
            self.gate_scalar = gate_scalar
            self.mem_out = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        else:
            self.ple = None
        if self.use_copy:
            self.copy_gate = nn.Linear(2 * d, 1)
            nn.init.zeros_(self.copy_gate.bias)
            with torch.no_grad():
                self.copy_gate.bias.fill_(-2.0)
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)
        self._rope_cache = {}

    def rope(self, T, device):
        key = (T, device)
        if key not in self._rope_cache:
            inv = 1.0 / (10000 ** (torch.arange(0, self.d, 2, device=device).float() / self.d))
            f = torch.arange(T, device=device).float()[:, None] * inv[None, :]
            self._rope_cache[key] = (f.cos()[None, None], f.sin()[None, None])
        return self._rope_cache[key]

    def ngram_keys(self, ids, n):
        """keys[:, t] = hash(ids[t-n+1 .. t]) in forward order, the same
        convention as NgramTable.key() (a reversed hash reads collisions)."""
        B, T = ids.shape
        keys = torch.zeros(B, T, dtype=torch.long, device=ids.device)
        for j in range(n):
            shift = n - 1 - j
            kk = torch.zeros(B, T, dtype=torch.long, device=ids.device)
            if shift:
                kk[:, shift:] = ids[:, :T - shift]
            else:
                kk = ids
            keys = (keys * 131 + kk) & (self.order - 1)
        return keys

    def memory(self, ids):
        """(m [B,T,d] count-weighted embedding, tok [B,T], prob [B,T])."""
        B, T = ids.shape
        m = torch.zeros(B, T, self.d, device=ids.device)
        tok = torch.zeros(B, T, dtype=torch.long, device=ids.device)
        prob = torch.zeros(B, T, device=ids.device)
        for n in sorted(self.ns, reverse=True):        # longest match wins
            if n not in self.tables:
                continue
            keys = self.ngram_keys(ids, n)
            tk, pr = self.tables[n].lookup(keys)
            e = self.embed(tk)
            m = m + (e * pr.unsqueeze(-1)).sum(-2)
            top, p0 = tk[..., 0], pr[..., 0]
            take = (p0 > prob)
            tok = torch.where(take, top, tok)
            prob = torch.where(take, p0, prob)
        return m, tok, prob

    def forward(self, ids):
        B, T = ids.shape
        x = self.embed(ids)
        cos, sin = self.rope(T, ids.device)
        m, tok, prob = self.memory(ids) if (self.use_copy or self.use_ple) else (None, None, None)
        for i, blk in enumerate(self.blocks):
            if self.use_ple:
                g = torch.sigmoid(self.gate[i](x))
                x = x + g * self.mem_out[i](m)
            x = blk(x, cos, sin) if self.layer_types[i] == "attn" else blk(x)
            if self.use_moe:
                x = x + self.moe[i](x)
        h = self.ln_f(x)
        logits = self.head(h)
        if self.use_copy:
            g = torch.sigmoid(self.copy_gate(torch.cat([h, m], -1)))     # [B,T,1]
            ok = (prob > 0)
            if self.copy_mode == "verified":
                ok = ok & (prob >= 0.5)
            bonus = g * self.copy_bonus * ok.float().unsqueeze(-1)
            logits = logits.scatter_add(-1, tok.unsqueeze(-1), bonus)
            self.copy_aux = (g.squeeze(-1), tok, prob)
        return logits

    def active_params(self):
        ple = {id(q) for q in self.ple.parameters()} if self.ple is not None else set()
        total = sum(p.numel() for p in self.parameters() if id(p) not in ple)
        if self.use_moe:
            exp = sum(p.numel() for m in self.moe for p in m.experts.parameters())
            total -= int(exp * (self.n_exp - 1) / self.n_exp)
        return total

    def table_params(self):
        return sum(p.numel() for p in self.ple.parameters()) if self.ple is not None else 0

    def table_bytes(self):
        b = sum(t.table_bytes for t in self.tables.values())
        if self.ple is not None:
            b += sum(p.numel() for p in self.ple.parameters()) * 2
        return b


# ----------------------------------------------------------------------- data
def load_corpus(paths, limit=None):
    buf = bytearray()
    for p in paths:
        with open(p, "rb") as fh:
            buf += fh.read()
        if limit and len(buf) >= limit:
            break
    return np.frombuffer(bytes(buf[:limit] if limit else bytes(buf)), dtype=np.uint8)
