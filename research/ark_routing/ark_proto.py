"""Faithful, readable PyTorch reference of the Ark mixer (arXiv:2612.06276).

Ark (Bick et al., 3 Dec 2026) routes every *entry* -- one token in one KV group
of one layer -- to exactly one of two memories:

  * the exponential (softmax) kernel, which keeps the entry in a KV cache, or
  * the linear kernel, which folds it into a fixed-size recurrent state.

Every query reads both memories and the two readouts are merged by their
normalizers.  A per-(layer, KV-group) linear router decides at write time.

This file is a reference, not the paper's Triton implementation (which needs a
Hopper GPU for log-state prefill).  It keeps the pieces that matter for a
scientific comparison:

  * shared data-dependent scalar decay in both kernels (Forgetting Attention /
    Mamba-2 style);
  * per-branch QK RMSNorm, and QK LoRA on the linear branch only;
  * a router trained only by the sampled-query KL to the full softmax
    distribution plus an adaptive one-sided budget penalty (straight-through);
  * normalizer-space merging of the two branch outputs;
  * a swish output gate and a gated MLP, as in the paper's block.

Deliberate simplifications, all reported with the results:
  * the linear branch is the naive O(T^2) form (exact, same math as the
    log-space chunkwise kernel, just slower);
  * the exponential branch scores all keys and masks non-retained ones instead
    of packing retained entries (exact, no speed benefit);
  * the router threshold is 0.5 (paper's value is not in the main text);
  * optional per-branch output RMSNorm is folded into the merge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# Configuration


@dataclass
class Cfg:
    vocab: int = 64
    d: int = 64
    layers: int = 4
    heads: int = 4
    kv_heads: int = 2
    head_dim: int = 16
    mlp_hidden: int = 128
    seq: int = 128
    # softmax | linear | hybrid | ark | ark_random | ark_periodic
    mode: str = "ark"
    feature_map: str = "1+elu"
    lora_rank: int = 4
    target_linear: float = 0.9          # c*_lin: paper targets 10% KV retention
    alignment_weight: float = 1.0      # lambda_approx
    num_aux_queries: int = 1           # |Q| per sequence
    router_threshold: float = 0.5      # tau
    budget_lambda_init: float = 0.1
    budget_lambda_lr: float = 0.05     # eta in Eq. 9
    budget_lambda_max: float = 1000.0
    budget_ema: float = 0.9
    qk_norm: bool = True
    out_gate: bool = True
    # Keep the recurrent branch (scores, normaliser, read-out) in fp32 even
    # when the rest of the model runs in half precision.
    linear_state_fp32: bool = False
    tie_embeddings: bool = False

    @property
    def hd(self) -> int:
        return self.head_dim

    @property
    def rep(self) -> int:  # query heads per KV group
        return self.heads // self.kv_heads


# ---------------------------------------------------------------------------
# Small helpers


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def feature_map(x: torch.Tensor, kind: str) -> torch.Tensor:
    """Non-negative feature map phi.  The paper's default is 1+elu."""
    if kind == "relu":
        return F.relu(x) + 1e-6
    if kind == "exp":
        return torch.exp(x.clamp(max=30.0))
    return F.elu(x) + 1.0


def causal_decay(g: torch.Tensor) -> torch.Tensor:
    """g: (B,T,KV) cumulative log-forget -> additive (B,KV,T,T) decay matrix.

    Entry [b,g,t,j] = g[t]-g[j] for j<=t (the log of f_{j:t}) and -inf for j>t.
    """
    T = g.shape[1]
    idx = torch.arange(T, device=g.device)
    causal = idx[None, :] <= idx[:, None]            # (T,T): j <= t
    decay = (g[:, :, None, :] - g[:, None, :, :]).permute(0, 3, 1, 2)  # B,KV,T,T
    return decay.masked_fill(~causal[None, None], NEG_INF)


def expand_kv(x: torch.Tensor, rep: int) -> torch.Tensor:
    # (B,KV,T,hd) -> (B,H,T,hd)
    return x.repeat_interleave(rep, dim=1) if rep > 1 else x


# ---------------------------------------------------------------------------
# The Ark mixer


class ArkMixer(nn.Module):
    """One Ark layer: routed exponential + linear memory, shared decay."""

    def __init__(self, cfg: Cfg, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.layer = layer_idx
        d, h, kvh, hd = cfg.d, cfg.heads, cfg.kv_heads, cfg.hd
        self.h, self.kvh, self.hd, self.rep = h, kvh, hd, cfg.rep
        self.eps = 1e-6
        self.scale = hd ** -0.5

        self.n1 = nn.Parameter(torch.ones(d))
        self.q_proj = nn.Linear(d, h * hd, bias=False)
        self.k_proj = nn.Linear(d, kvh * hd, bias=False)
        self.v_proj = nn.Linear(d, kvh * hd, bias=False)
        self.o_proj = nn.Linear(h * hd, d, bias=False)
        self.f_proj = nn.Linear(d, kvh, bias=True)       # decay logits
        self.router_proj = nn.Linear(d, kvh, bias=False)  # W_R per KV group
        # Swish output gate on the mixer output (paper Sec. 3.3).
        self.g_proj = nn.Linear(d, h * hd, bias=False) if cfg.out_gate else None

        # Per-branch QK RMSNorm scales.
        self.qe_scale = nn.Parameter(torch.ones(hd))
        self.ke_scale = nn.Parameter(torch.ones(hd))
        self.ql_scale = nn.Parameter(torch.ones(hd))
        self.kl_scale = nn.Parameter(torch.ones(hd))

        # Linear-branch-only QK LoRA, applied before the per-branch norm.
        r = cfg.lora_rank
        self.q_lora_a = nn.Linear(d, r, bias=False) if r else None
        self.q_lora_b = nn.Linear(r, h * hd, bias=False) if r else None
        self.k_lora_a = nn.Linear(d, r, bias=False) if r else None
        self.k_lora_b = nn.Linear(r, kvh * hd, bias=False) if r else None

        # Adaptive budget multiplier (not a parameter: no gradient).
        self.register_buffer("budget_lambda", torch.tensor(float(cfg.budget_lambda_init)))
        self.register_buffer("deficit_ema", torch.zeros(()))
        self.register_buffer("last_retention", torch.zeros(()))
        self._sampled = None

    # -- projections --------------------------------------------------------
    def _decay_logits(self, x: torch.Tensor) -> torch.Tensor:
        # f_t = sigmoid(.) in (0,1); log f = logsigmoid, cumulative sum.
        logf = F.logsigmoid(self.f_proj(x).float())  # (B,T,KV) <= 0
        # Kept in fp32 for the scan, then cast to the activation dtype: the
        # paper stores recurrent state in fp32 by default, but the branch
        # math must stay in one dtype to be measurable in f16.
        return torch.cumsum(logf, dim=1).to(x.dtype)

    def _branch_qk(self, x: torch.Tensor):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.hd)
        k = self.k_proj(x).view(B, T, self.kvh, self.hd)
        qe = rms_norm(q, self.eps) * self.qe_scale
        ke = rms_norm(k, self.eps) * self.ke_scale
        if self.q_lora_a is not None:
            ql = q + self.q_lora_b(self.q_lora_a(x)).view(B, T, self.h, self.hd)
            kl = k + self.k_lora_b(self.k_lora_a(x)).view(B, T, self.kvh, self.hd)
        else:
            ql, kl = q, k
        ql = rms_norm(ql, self.eps) * self.ql_scale
        kl = rms_norm(kl, self.eps) * self.kl_scale
        return qe, ke, ql, kl

    # -- routing ------------------------------------------------------------
    def _retain(self, router_logits: torch.Tensor, rng: torch.Generator | None):
        """Hard routing decision per entry: True = exponential (KV) memory."""
        mode = self.cfg.mode
        p = torch.sigmoid(router_logits)
        if mode == "ark_random":
            keep = 1.0 - self.cfg.target_linear
            return torch.rand(p.shape, generator=rng, device=p.device) < keep
        if mode == "ark_periodic":
            # Evenly spaced fraction of entries retained, content-agnostic.
            T = p.shape[1]
            stride = max(1, int(round(1.0 / max(1e-6, 1.0 - self.cfg.target_linear))))
            idx = torch.arange(T, device=p.device)
            return ((idx % stride) == 0)[None, :, None].expand_as(p)
        if mode in ("ark",):
            return p > self.cfg.router_threshold
        # Non-ark modes never route (their branches are fixed per layer).
        return torch.zeros_like(p, dtype=torch.bool)

    # -- main ---------------------------------------------------------------
    def forward(self, x: torch.Tensor, rng: torch.Generator | None = None,
                retain_override: torch.Tensor | None = None):
        cfg = self.cfg
        B, T, _ = x.shape
        h, kvh, hd, rep = self.h, self.kvh, self.hd, self.rep
        mode = self.layer_mode()

        xn = rms_norm(x) * self.n1
        qe, ke, ql, kl = self._branch_qk(xn)
        v = self.v_proj(xn).view(B, T, kvh, hd)
        g = self._decay_logits(xn)                       # (B,T,KV)
        decay = causal_decay(g)                         # (B,KV,T,T)

        router_logits = self.router_proj(xn)             # (B,T,KV)
        if retain_override is not None:
            retain = retain_override
        elif mode in ("softmax", "linear", "hybrid"):
            retain = torch.zeros(B, T, kvh, dtype=torch.bool, device=x.device)
        else:
            retain = self._retain(router_logits, rng)
        with torch.no_grad():
            self.last_retention = retain.float().mean()

        # Expand KV heads to query heads.
        qe_h, ql_h = qe.transpose(1, 2), ql.transpose(1, 2)          # B,H,T,hd
        ke_h, kl_h = expand_kv(ke.transpose(1, 2), rep), expand_kv(kl.transpose(1, 2), rep)
        v_h = expand_kv(v.transpose(1, 2), rep)
        decay_h = decay.repeat_interleave(rep, dim=1)               # B,H,T,T
        retain_h = retain.transpose(1, 2).repeat_interleave(rep, dim=1)  # B,H,T

        # ---- full-kernel scores (teacher + linear denominator) -------------
        s_full_e = torch.matmul(qe_h, ke_h.transpose(-1, -2)) * self.scale + decay_h
        a_full_e = torch.softmax(s_full_e, dim=-1)                  # P^exp

        cd = (torch.float32 if (cfg.linear_state_fp32 and x.dtype != torch.float32)
              else x.dtype)
        phi_q = feature_map(ql_h.to(cd), cfg.feature_map)
        phi_k = feature_map(kl_h.to(cd), cfg.feature_map)
        s_full_l = torch.matmul(phi_q, phi_k.transpose(-1, -2)) * self.scale + decay_h.to(cd)
        s_full_l = torch.exp(s_full_l)                              # non-negative weights
        a_full_l = s_full_l / s_full_l.sum(-1, keepdim=True).clamp_min(torch.finfo(cd).tiny)

        tiny = torch.finfo(x.dtype).tiny
        # ---- exponential branch over retained entries ---------------------
        s_e = s_full_e.masked_fill(~retain_h[:, :, None, :], NEG_INF)
        m_e = s_e.max(dim=-1, keepdim=True).values
        finite = torch.isfinite(m_e)
        m_e = torch.where(finite, m_e, torch.zeros_like(m_e))
        a_e = torch.exp(s_e - m_e)
        den_e = a_e.sum(-1)
        num_e = torch.matmul(a_e, v_h)
        logz_e = torch.log(den_e.clamp_min(tiny)) + m_e.squeeze(-1)
        logz_e = torch.where(den_e > 0, logz_e, torch.full_like(logz_e, NEG_INF))
        out_e = num_e / den_e.clamp_min(tiny)[..., None]

        # ---- linear branch over non-retained entries ----------------------
        s_l = s_full_l.masked_fill(retain_h[:, :, None, :], 0.0)
        den_l = s_l.sum(-1)
        num_l = torch.matmul(s_l, v_h.to(cd)).to(x.dtype)
        logz_l = torch.log(den_l.clamp_min(torch.finfo(cd).tiny)).to(x.dtype)
        logz_l = torch.where(den_l > 0, logz_l, torch.full_like(logz_l, NEG_INF))
        out_l = (num_l / den_l.clamp_min(torch.finfo(cd).tiny)[..., None].to(x.dtype))

        # ---- merge in normalizer space (paper Sec. 4.3) --------------------
        if mode == "softmax":
            out = torch.matmul(a_full_e, v_h)
        elif mode == "linear":
            out = torch.matmul(a_full_l, v_h)
        else:
            logz = torch.logaddexp(logz_e, logz_l)
            w_e = torch.exp(logz_e - logz)
            w_l = torch.exp(logz_l - logz)
            out = w_e[..., None] * out_e + w_l[..., None] * out_l

        out = out.transpose(1, 2).reshape(B, T, h * hd)
        if self.g_proj is not None:
            out = rms_norm(out, self.eps) * F.silu(self.g_proj(xn))
        x = x + self.o_proj(out)
        return x

    def layer_mode(self) -> str:
        mode = self.cfg.mode
        if mode == "hybrid":
            return "softmax" if self.layer % 2 == 0 else "linear"
        if mode in ("ark", "ark_random", "ark_periodic"):
            return "ark"
        return mode

    # -- router objective (paper Sec. 3.2) ---------------------------------
    def aux_loss(self, x: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        """Router-only loss.  Backbone tensors are detached: the router gets no
        gradient from the language-modeling loss, and the backbone none here."""
        cfg = self.cfg
        if cfg.mode != "ark" or cfg.alignment_weight == 0.0:
            return x.new_zeros(()), 0.0, 0.0
        B, T, _ = x.shape
        h, kvh, hd, rep = self.h, self.kvh, self.hd, self.rep
        xn = rms_norm(x.detach()) * self.n1.detach()
        # The router projection is outside no_grad: the auxiliary loss is the
        # only thing that trains it.
        router_logits = self.router_proj(xn)
        with torch.no_grad():
            qe, ke, ql, kl = self._branch_qk(xn)
            v = self.v_proj(xn).view(B, T, kvh, hd)
            g = self._decay_logits(xn)
            decay = causal_decay(g)
            retain = torch.sigmoid(router_logits) > cfg.router_threshold

            qe_h = qe.transpose(1, 2)
            ke_h = expand_kv(ke.transpose(1, 2), rep)
            ql_h = ql.transpose(1, 2)
            kl_h = expand_kv(kl.transpose(1, 2), rep)
            decay_h = decay.repeat_interleave(rep, dim=1)

            s_e = torch.matmul(qe_h, ke_h.transpose(-1, -2)) * self.scale + decay_h
            teacher = torch.softmax(s_e, dim=-1)
            s_l = torch.matmul(feature_map(ql_h, cfg.feature_map),
                               feature_map(kl_h, cfg.feature_map).transpose(-1, -2)) * self.scale + decay_h
            w_l = torch.exp(s_l)
            a_l = w_l / w_l.sum(-1, keepdim=True).clamp_min(1e-30)
            # Sample |Q| query positions per sequence (shared across layers).
            idx = self._sampled
            if idx is None:
                idx = torch.randint(0, T, (B, cfg.num_aux_queries), device=x.device)
            bi = torch.arange(B, device=x.device).repeat_interleave(cfg.num_aux_queries)
            rows = idx.reshape(-1)
            te = teacher[bi, :, rows]                       # N,H,T
            ae = torch.softmax(s_e[bi, :, rows], dim=-1)
            al = a_l[bi, :, rows]

        p = torch.sigmoid(router_logits).transpose(1, 2).repeat_interleave(rep, dim=1)
        pj = p[bi]                                         # N,H,T
        mix = pj * ae + (1 - pj) * al
        mix = mix / mix.sum(-1, keepdim=True).clamp_min(1e-30)
        kl = (te * (te.clamp_min(1e-12).log() - mix.clamp_min(1e-12).log())).sum(-1)

        approx = kl.mean()
        # One-sided budget penalty, pooled over layers/KV groups per sequence.
        # A straight-through estimator lets the smooth surrogate carry gradient.
        hard_lin = (1.0 - retain.float()).mean()
        soft_lin = (1.0 - torch.sigmoid(router_logits)).mean()
        ste = hard_lin + soft_lin - soft_lin.detach()
        deficit = (cfg.target_linear - ste).clamp_min(0.0)
        budget = deficit.pow(2)
        loss = cfg.alignment_weight * approx + self.budget_lambda.detach().clone() * budget
        if self.training:
            with torch.no_grad():
                shortfall = cfg.target_linear - float(hard_lin)
                self.deficit_ema.mul_(cfg.budget_ema).add_((1 - cfg.budget_ema) * shortfall)
                self.budget_lambda.mul_(
                    math.exp(cfg.budget_lambda_lr * max(0.0, float(self.deficit_ema))))
                self.budget_lambda.clamp_(0.0, cfg.budget_lambda_max)
        return loss, float(retain.float().mean().detach()), float(kl.mean().detach())


# ---------------------------------------------------------------------------
# The block and the language model


class ArkBlock(nn.Module):
    """Ark mixer + gated MLP with pre-norm residuals (paper Sec. 3.3)."""

    def __init__(self, cfg: Cfg, layer_idx: int):
        super().__init__()
        self.cfg = cfg
        self.mixer = ArkMixer(cfg, layer_idx)
        self.n2 = nn.Parameter(torch.ones(cfg.d))
        hidden = cfg.mlp_hidden
        self.w1 = nn.Linear(cfg.d, hidden, bias=False)
        self.w3 = nn.Linear(cfg.d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg.d, bias=False)

    def forward(self, x, rng=None, retain_override=None):
        x = self.mixer(x, rng=rng, retain_override=retain_override)
        xn = rms_norm(x) * self.n2
        x = x + self.w2(F.silu(self.w1(xn)) * self.w3(xn))
        return x

    def aux_loss(self, x):
        return self.mixer.aux_loss(x)

    @property
    def last_retention(self):
        return float(self.mixer.last_retention)


class ArkLM(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList([ArkBlock(cfg, i) for i in range(cfg.layers)])
        self.norm = nn.Parameter(torch.ones(cfg.d))
        self.head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.emb.weight

    def forward(self, ids, rng=None, retain_override=None):
        x = self.emb(ids)
        sampled = None
        if self.cfg.mode == "ark":
            sampled = torch.randint(0, ids.shape[1], (ids.shape[0], self.cfg.num_aux_queries),
                                    device=ids.device)
        for blk in self.blocks:
            blk.mixer._sampled = sampled
            x = blk(x, rng=rng, retain_override=retain_override)
        logits = self.head(rms_norm(x) * self.norm)
        return logits

    def aux_loss(self, ids):
        """Sum of per-layer router losses on the same input (detached graph)."""
        x = self.emb(ids)
        total = x.new_zeros(())
        keep_sum, kl_sum, n = 0.0, 0.0, 0
        for blk in self.blocks:
            blk.mixer._sampled = None
            aux, keep, kl = blk.aux_loss(x)
            total = total + aux
            keep_sum += keep
            kl_sum += kl
            n += 1
        return total / max(n, 1), keep_sum / max(n, 1), kl_sum / max(n, 1)

    def retention_per_layer(self) -> list[float]:
        return [blk.last_retention for blk in self.blocks]


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def memory_scalars(cfg: Cfg, retention: float) -> dict:
    """Stored scalars per sequence at inference, following Ark's accounting.

    KV entries count key+value; the recurrent state counts S (hd*hd) and z (hd)
    per KV group per layer.  Metadata (positions, log-forget) is reported
    separately because the paper excludes it from its idealized count.
    """
    T, L, hd, kvh = cfg.seq, cfg.layers, cfg.hd, cfg.kv_heads
    kv_full = T * hd * kvh * 2
    state = kvh * (hd * hd + hd)
    mode = cfg.mode
    if mode in ("softmax",):
        kv, st = L * kv_full, 0
    elif mode in ("linear",):
        kv, st = 0, L * state
    elif mode == "hybrid":
        attn = L // 2
        kv, st = attn * kv_full, (L - attn) * state
    else:
        kv, st = int(round(L * retention * kv_full)), L * state
    return {"kv": kv, "state": st,
            "metadata": int(round(L * retention * T)) if mode.startswith("ark") else 0}
