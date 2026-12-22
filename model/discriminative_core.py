"""4-Head Non-Generative Discriminative Core for Rebar (opt-in, CQ-ready).

Instead of forcing a tiny autoregressive byte model to generate prose or
relying on brittle hand-coded grammar rules, this bidirectional encoder
produces all four non-generative primitives in a single forward pass:

1. Rerank head      : scores (query, candidate_passage/sentence) relevance.
2. Span pointer head: predicts exact (start, end, answerable) copy spans for
                      extractive QA, argument binding, and summarization.
3. Tool/intent head : description-conditioned cosine/bilinear scoring over
                      (query, tool_description) for unseen-tool generalization.
4. NLI/verify head  : 3-way (entails / contradicts / insufficient) grounding
                      verifier with temperature-calibrated abstention.

Designed to quantize cleanly with the Rust Cactus CQ kernel
(`decoder-rs/src/cq.rs`, group_size=128, Lloyd-Max Gaussian codebooks).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CQ_GROUP_SIZE = 128

# Exact Lloyd-Max Gaussian codebooks matching `decoder-rs/src/cq.rs`
# and `cactus/model/quantize.py`.
_CQ_CODEBOOKS: Dict[int, Tuple[float, ...]] = {
    2: (-1.5066708, -0.4514406, 0.4529475, 1.5099326),
    3: (
        -2.1412479, -1.3337165, -0.7483983, -0.2377402,
        0.2500446, 0.7555868, 1.3379826, 2.1476363,
    ),
    4: (
        -2.7099900, -2.0444556, -1.5947570, -1.2333362,
        -0.9222140, -0.6395374, -0.3726639, -0.1144507,
        0.1438063, 0.4039890, 0.6726934, 0.9614053,
        1.2755258, 1.6370588, 2.0844264, 2.7410141,
    ),
}

_HADAMARD_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, device, dtype)
    if key in _HADAMARD_CACHE:
        return _HADAMARD_CACHE[key]
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h / math.sqrt(n)).to(device=device, dtype=dtype)
    _HADAMARD_CACHE[key] = h
    return h


def cq_quantize_tensor(w: torch.Tensor, bits: int = 3, group_size: int = CQ_GROUP_SIZE) -> torch.Tensor:
    """Differentiable straight-through Cactus CQ fake quantization."""
    if bits not in _CQ_CODEBOOKS:
        raise ValueError(f"Unsupported CQ bits={bits}; expected one of {sorted(_CQ_CODEBOOKS)}")
    orig_dtype = w.dtype
    cols = w.shape[-1]
    pad = (-cols) % group_size
    wp = F.pad(w.float(), (0, pad)) if pad else w.float()
    groups = wp.reshape(*wp.shape[:-1], -1, group_size)

    h = _hadamard_matrix(group_size, wp.device, torch.float32)
    rot = groups @ h
    norm = torch.linalg.norm(rot, dim=-1, keepdim=True)
    unit = rot / torch.clamp(norm, min=1e-12)
    norm_f16 = norm.half().float()

    cb = torch.tensor(_CQ_CODEBOOKS[bits], device=wp.device, dtype=torch.float32) / math.sqrt(group_size)
    # Nearest codebook centroid per coordinate
    idx = torch.argmin(torch.abs(unit.unsqueeze(-1) - cb), dim=-1)
    deq = (cb[idx] * norm_f16) @ h
    deq = deq.reshape(wp.shape)
    if pad:
        deq = deq[..., :cols]
    deq = deq.to(orig_dtype)
    return w + (deq - w).detach()


class CqLinear(nn.Linear):
    """Linear layer with optional Cactus CQ straight-through quantization."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, cq_bits: Optional[int] = None):
        super().__init__(in_features, out_features, bias=bias)
        self.cq_bits = cq_bits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = cq_quantize_tensor(self.weight, self.cq_bits) if self.cq_bits is not None else self.weight
        return F.linear(x, w, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class BidirectionalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, cq_bits: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = CqLinear(d_model, 3 * d_model, bias=False, cq_bits=cq_bits)
        self.out = CqLinear(d_model, d_model, bias=False, cq_bits=cq_bits)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(x).view(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # attn_mask: [B, T] bool (True = keep) -> [B, 1, 1, T]
        sdpa_mask = None
        if attn_mask is not None:
            sdpa_mask = attn_mask[:, None, None, :].bool()

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, cq_bits: Optional[int] = None):
        super().__init__()
        self.gate_up = CqLinear(d_model, 2 * hidden_dim, bias=False, cq_bits=cq_bits)
        self.down = CqLinear(hidden_dim, d_model, bias=False, cq_bits=cq_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, hidden_dim: int, cq_bits: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BidirectionalAttention(d_model, n_heads, cq_bits=cq_bits, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, hidden_dim, cq_bits=cq_bits)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class DiscriminativeCoreConfig:
    vocab_size: int = 16384
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    ffn_mult: float = 3.0
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    dropout: float = 0.05
    cq_bits: Optional[int] = None  # None = fp32/bf16, 2/3/4 = Cactus CQ QAT

    @classmethod
    def preset(cls, name: str, cq_bits: Optional[int] = None) -> "DiscriminativeCoreConfig":
        presets = {
            "micro": cls(vocab_size=4096, d_model=128, n_layers=2, n_heads=4, ffn_mult=2.5, max_seq_len=512, dropout=0.0, cq_bits=cq_bits),
            "small_25m": cls(vocab_size=16384, d_model=384, n_layers=8, n_heads=6, ffn_mult=3.0, max_seq_len=1024, cq_bits=cq_bits),
            "base_50m": cls(vocab_size=16384, d_model=512, n_layers=12, n_heads=8, ffn_mult=3.0, max_seq_len=2048, cq_bits=cq_bits),
            "large_110m": cls(vocab_size=16384, d_model=768, n_layers=12, n_heads=12, ffn_mult=3.0, max_seq_len=2048, cq_bits=cq_bits),
        }
        if name not in presets:
            raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(presets)}")
        return presets[name]


class DiscriminativeCore(nn.Module):
    """Shared bidirectional encoder with 4 non-generative discriminative heads."""

    NLI_ENTAILS = 0
    NLI_CONTRADICTS = 1
    NLI_INSUFFICIENT = 2

    def __init__(self, cfg: DiscriminativeCoreConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        hidden_dim = int(round(cfg.d_model * cfg.ffn_mult / 64)) * 64
        self.layers = nn.ModuleList(
            [
                EncoderBlock(cfg.d_model, cfg.n_heads, hidden_dim, cq_bits=cfg.cq_bits, dropout=cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.norm = RMSNorm(cfg.d_model)

        # Learned attention pooling for sequence-level heads
        self.pool_gate = nn.Linear(cfg.d_model, 1, bias=False)

        # Head 1: Cross-encoder reranker (scalar relevance logit)
        self.rerank_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, 1),
        )

        # Head 2: Extractive span pointer (start_logit, end_logit per token + answerable logit)
        self.span_start_end = nn.Linear(cfg.d_model, 2)
        self.span_answerable = nn.Linear(cfg.d_model, 1)

        # Head 3: Description-conditioned tool/intent projection (L2-normalized space)
        self.tool_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.tool_logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

        # Head 4: NLI / grounding verifier (entails / contradicts / insufficient)
        self.nli_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model // 2, 3),
        )

        # Post-hoc temperature calibration parameters (fitted on heldout hard negatives)
        self.register_buffer("nli_temperature", torch.tensor(1.0))
        self.register_buffer("abstain_temperature", torch.tensor(1.0))
        self.register_buffer("abstain_threshold", torch.tensor(0.5))

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        head_dim = self.cfg.d_model // self.cfg.n_heads
        inv_freq = 1.0 / (
            self.cfg.rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [T, D/2]
        cos = freqs.cos()[None, None, :, :].to(dtype)
        sin = freqs.sin()[None, None, :, :].to(dtype)
        return cos, sin

    def encode(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(token_states [B, T, D], pooled_state [B, D])`."""
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.cfg.max_seq_len}")
        x = self.embed(input_ids)
        cos, sin = self._rope_cos_sin(seq_len, x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask)
        h = self.norm(x)

        gate = self.pool_gate(h).squeeze(-1)  # [B, T]
        if attn_mask is not None:
            gate = gate.masked_fill(~attn_mask.bool(), -1e9)
        weights = F.softmax(gate, dim=-1).unsqueeze(-1)
        pooled = (h * weights).sum(dim=1)
        return h, pooled

    def forward_rerank(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return relevance logits `[B]`."""
        _, pooled = self.encode(input_ids, attn_mask)
        return self.rerank_head(pooled).squeeze(-1)

    def forward_span(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return `start_logits [B, T]`, `end_logits [B, T]`, `answerable_logit [B]`."""
        h, pooled = self.encode(input_ids, attn_mask)
        se = self.span_start_end(h)
        start_logits = se[..., 0]
        end_logits = se[..., 1]
        if attn_mask is not None:
            mask = ~attn_mask.bool()
            start_logits = start_logits.masked_fill(mask, -1e9)
            end_logits = end_logits.masked_fill(mask, -1e9)
        ans_logit = self.span_answerable(pooled).squeeze(-1)
        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "answerable_logit": ans_logit,
            "answerable_prob": torch.sigmoid(ans_logit / self.abstain_temperature.clamp(min=0.05)),
        }

    def encode_for_tool(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return L2-normalized embedding `[B, D]` for description-conditioned tool matching."""
        _, pooled = self.encode(input_ids, attn_mask)
        return F.normalize(self.tool_proj(pooled), p=2, dim=-1)

    def score_tools(self, query_emb: torch.Tensor, tool_embs: torch.Tensor) -> torch.Tensor:
        """Return scaled cosine logits `[B, N_tools]`."""
        scale = self.tool_logit_scale.exp().clamp(max=50.0)
        return scale * (query_emb @ tool_embs.T)

    def forward_nli(
        self,
        input_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return calibrated NLI logits `[B, 3]` and probabilities."""
        _, pooled = self.encode(input_ids, attn_mask)
        logits = self.nli_head(pooled)
        scaled = logits / self.nli_temperature.clamp(min=0.05)
        probs = F.softmax(scaled, dim=-1)
        return {"logits": logits, "calibrated_probs": probs}

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def estimated_cq_bytes(self, bits: int = 2, emb_bits: int = 4) -> int:
        """Estimate packed Cactus CQ footprint in bytes (matching Needle 4/2 map)."""
        bpw_body = bits + 16.0 / CQ_GROUP_SIZE
        bpw_emb = emb_bits + 16.0 / CQ_GROUP_SIZE
        total_bits = 0.0
        for name, p in self.named_parameters():
            if "embed" in name:
                total_bits += p.numel() * bpw_emb
            elif p.ndim >= 2 and "layers." in name:
                total_bits += p.numel() * bpw_body
            else:
                total_bits += p.numel() * 16.0  # FP16 norms & tiny heads
        return int(math.ceil(total_bits / 8.0))
