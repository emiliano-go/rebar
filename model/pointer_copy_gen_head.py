"""Compact Cross-Attention + Pointer-Copy Generative Head for ModernBERT-base.

Sits on top of frozen ModernBERT-base (768-D encoder hidden states) as a 5th head:
- 3-layer Transformer decoder (d_model=384, n_heads=6, SwiGLU d_ff=1024, RMSNorm, RoPE)
- Factorized tied token embedding & LM head (vocab_size=50368, d_emb=128 -> d_model=384)
- Native Pointer-Copy Gate:
    p_copy = sigmoid(W_copy([dec_h, cross_ctx, tok_emb]))
    P_copy = scatter_add(mean_head_cross_attn_weights, src_input_ids)
    P_final = (1 - p_copy) * P_vocab + p_copy * P_copy
- Optional hard numeric mask during generation to block any digit-bearing token
  not present in the source evidence.
- Projected CQ4 (emb) + CQ3 (body) footprint: ~6.2 MiB (<= 8 MiB target).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_SPAN_RE = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class PointerCopyConfig:
    vocab_size: int = 50368
    enc_dim: int = 768
    d_model: int = 384
    d_emb: int = 128
    n_layers: int = 3
    n_heads: int = 6
    d_ff: int = 1024
    dropout: float = 0.05
    max_seq_len: int = 256
    bos_token_id: int = 50281  # ModernBERT [CLS]
    eos_token_id: int = 50282  # ModernBERT [SEP]
    pad_token_id: int = 50283  # ModernBERT [PAD]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(orig_dtype) * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, half]
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v) if use_cache else None

        if past_kv is None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=(T > 1),
            )
        elif T == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        else:
            total_k = k.shape[2]
            past_len = total_k - T
            row_idx = torch.arange(T, device=x.device).unsqueeze(1) + past_len
            col_idx = torch.arange(total_k, device=x.device).unsqueeze(0)
            causal_mask = col_idx <= row_idx  # [T, total_k] bool
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=causal_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(attn_out), present_kv


class CrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def project_kv(self, enc_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = enc_kv.shape
        k = self.k_proj(enc_kv).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, S, Dh]
        v = self.v_proj(enc_kv).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, S, Dh]
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        enc_kv: Optional[torch.Tensor],
        src_attention_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
        precomputed_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, Dh]
        if precomputed_kv is not None:
            k, v = precomputed_kv
        else:
            assert enc_kv is not None
            k, v = self.project_kv(enc_kv)

        # Compute explicit attention weights in fp32 when needed for pointer-copy
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # [B, H, T, S]
        if src_attention_mask is not None:
            # src_attention_mask: [B, S] with 1 for valid, 0 for pad
            mask = (src_attention_mask == 0).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, S]
            scores = scores.masked_fill(mask, -1e9)

        weights = F.softmax(scores, dim=-1)  # [B, H, T, S] in fp32
        weights_drop = self.dropout(weights) if self.training else weights
        ctx = torch.matmul(weights_drop.to(v.dtype), v)  # [B, H, T, Dh]
        ctx = ctx.transpose(1, 2).contiguous().view(B, T, D)
        out = self.out_proj(ctx)

        if return_weights:
            # Mean across heads -> [B, T, S] in fp32, exact sum == 1.0
            mean_weights = weights.mean(dim=1)
            return out, mean_weights
        return out, None


class DecoderLayer(nn.Module):
    def __init__(self, cfg: PointerCopyConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = CrossAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.norm3 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_kv: Optional[torch.Tensor],
        cos: torch.Tensor,
        sin: torch.Tensor,
        src_attention_mask: Optional[torch.Tensor] = None,
        return_cross_info: bool = False,
        past_self_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_cross_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[tuple[torch.Tensor, torch.Tensor]],
    ]:
        sa_out, present_self_kv = self.self_attn(
            self.norm1(x), cos, sin, past_kv=past_self_kv, use_cache=use_cache
        )
        x = x + self.dropout(sa_out)
        cross_ctx, cross_weights = self.cross_attn(
            self.norm2(x),
            enc_kv,
            src_attention_mask=src_attention_mask,
            return_weights=return_cross_info,
            precomputed_kv=precomputed_cross_kv,
        )
        x = x + self.dropout(cross_ctx)
        x = x + self.dropout(self.ffn(self.norm3(x)))
        if return_cross_info:
            return x, cross_ctx, cross_weights, present_self_kv
        return x, None, None, present_self_kv


class PointerCopyGenHead(nn.Module):
    """5th head for frozen ModernBERT-base: Cross-Attention + Pointer-Copy Generative Head."""

    def __init__(self, cfg: Optional[PointerCopyConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or PointerCopyConfig()
        c = self.cfg

        # Factorized tied token embedding + LM projection
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_emb)
        self.emb_in_proj = nn.Linear(c.d_emb, c.d_model, bias=False)
        self.emb_out_proj = nn.Linear(c.d_model, c.d_emb, bias=False)

        # Project frozen ModernBERT-base 768-D hidden states to decoder d_model
        self.enc_proj = nn.Linear(c.enc_dim, c.d_model, bias=False)
        self.enc_norm = RMSNorm(c.d_model)

        self.layers = nn.ModuleList([DecoderLayer(c) for _ in range(c.n_layers)])
        self.final_norm = RMSNorm(c.d_model)

        # Pointer-copy gate: p_copy = sigmoid(W_copy([dec_h, cross_ctx, tok_emb_proj]))
        self.copy_gate = nn.Linear(c.d_model * 3, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def precompute_encoder_kv(
        self, enc_hidden: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Precompute per-layer cross-attention (K, V) tensors once before decoding."""
        enc_kv = self.enc_norm(self.enc_proj(enc_hidden))
        return [layer.cross_attn.project_kv(enc_kv) for layer in self.layers]

    def forward(
        self,
        enc_hidden: Optional[torch.Tensor],
        src_input_ids: torch.Tensor,
        dec_input_ids: torch.Tensor,
        src_attention_mask: Optional[torch.Tensor] = None,
        copy_source_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        past_kv: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        precomputed_cross_kv: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Forward pass computing exact P_final = (1 - p_copy) * P_vocab + p_copy * P_copy.

        Args:
            enc_hidden: [B, S, 768] frozen ModernBERT-base encoder hidden states
                (may be None if precomputed_cross_kv is provided).
            src_input_ids: [B, S] source token IDs for pointer-copy scatter-add.
            dec_input_ids: [B, T] decoder input token IDs (shifted right, starting with BOS).
            src_attention_mask: [B, S] 1 for valid source tokens, 0 for padding.
            copy_source_mask: Optional [B, S] mask restricting the pointer-copy
                distribution to a source span (typically the user query, not the
                tool schema). Copy weights are renormalized over the span.
            labels: Optional [B, T] target token IDs for NLL loss computation.
            ignore_index: Label value to ignore in loss (default -100).
            past_kv: Optional per-layer cached self-attention (k, v) tuples.
            precomputed_cross_kv: Optional per-layer precomputed cross-attention (k, v) tuples.
            use_cache: If True, return updated `present_kv` for incremental decoding.

        Returns:
            dict containing:
              - p_final: [B, T, V] float32 exact probability distribution (sum == 1.0)
              - p_copy: [B, T, 1] float32 copy gate probabilities
              - p_copy_dist: [B, T, V] float32 pointer-copy distribution
              - cross_attn: [B, T, S] float32 mean-head cross-attention weights
              - loss: scalar NLL loss (if labels is not None)
              - present_kv: list of per-layer (k, v) tuples (if use_cache is True)
        """
        B, T = dec_input_ids.shape
        device = dec_input_ids.device

        # Project encoder states (skipped when precomputed_cross_kv is supplied)
        enc_kv = None
        if precomputed_cross_kv is None:
            assert enc_hidden is not None
            enc_kv = self.enc_norm(self.enc_proj(enc_hidden))

        # Factorized token embeddings
        tok_h = self.emb_in_proj(self.tok_emb(dec_input_ids))  # [B, T, d_model]
        x = tok_h

        past_len = past_kv[0][0].shape[2] if past_kv is not None else 0
        cos, sin = _build_rope_cache(
            T,
            self.cfg.d_model // self.cfg.n_heads,
            device,
            x.dtype,
            offset=past_len,
        )

        cross_ctx = None
        cross_weights = None
        present_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            is_last = idx == (len(self.layers) - 1)
            layer_past = past_kv[idx] if past_kv is not None else None
            layer_cross_kv = precomputed_cross_kv[idx] if precomputed_cross_kv is not None else None
            x, ctx, w, pkv = layer(
                x,
                enc_kv,
                cos,
                sin,
                src_attention_mask=src_attention_mask,
                return_cross_info=is_last,
                past_self_kv=layer_past,
                precomputed_cross_kv=layer_cross_kv,
                use_cache=use_cache,
            )
            if use_cache and pkv is not None:
                present_kv.append(pkv)
            if is_last:
                cross_ctx = ctx
                cross_weights = w

        dec_h = self.final_norm(x)  # [B, T, d_model]

        # Vocabulary distribution via factorized tied LM head (computed in fp32 for stability)
        lm_h = self.emb_out_proj(dec_h)  # [B, T, d_emb]
        vocab_logits = F.linear(lm_h.float(), self.tok_emb.weight.float())  # [B, T, V]
        p_vocab = F.softmax(vocab_logits, dim=-1)  # [B, T, V], sum == 1.0

        # Pointer-copy gate: [B, T, 1]
        gate_in = torch.cat([dec_h, cross_ctx, tok_h], dim=-1)
        p_copy = torch.sigmoid(self.copy_gate(gate_in).float())  # [B, T, 1]

        # Scatter-add cross-attention weights [B, T, S] onto vocab [B, T, V]
        src_ids_exp = src_input_ids.unsqueeze(1).expand(B, T, -1)  # [B, T, S]
        p_copy_dist = torch.zeros(B, T, self.cfg.vocab_size, device=device, dtype=torch.float32)
        copy_weights = cross_weights.float()
        if copy_source_mask is not None:
            span = copy_source_mask.to(device=device, dtype=torch.bool).unsqueeze(1)  # [B, 1, S]
            copy_weights = copy_weights * span
            denom = copy_weights.sum(dim=-1, keepdim=True)
            # If the span holds no attention mass, fall back to a uniform
            # distribution over the span (never over the masked schema), so the
            # mixture stays valid and still cannot copy schema-only values.
            uniform_span = span.float() / span.float().sum(
                dim=-1, keepdim=True).clamp(min=1.0)
            copy_weights = torch.where(
                denom > 0,
                copy_weights / denom.clamp(min=1e-9),
                uniform_span,
            )
        p_copy_dist.scatter_add_(2, src_ids_exp, copy_weights)

        # Exact mixture distribution: sum(dim=-1) == 1.0
        p_final = (1.0 - p_copy) * p_vocab + p_copy * p_copy_dist

        out: dict[str, torch.Tensor] = {
            "p_final": p_final,
            "p_copy": p_copy,
            "p_copy_dist": p_copy_dist,
            "cross_attn": cross_weights,
        }
        if use_cache:
            out["present_kv"] = present_kv  # type: ignore[assignment]

        if labels is not None:
            valid_mask = labels != ignore_index
            safe_labels = labels.masked_fill(~valid_mask, 0)
            target_probs = p_final.gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)  # [B, T]
            nll = -torch.log(target_probs + 1e-9)
            loss = (nll * valid_mask.float()).sum() / valid_mask.float().sum().clamp(min=1.0)
            out["loss"] = loss

        return out

    @torch.no_grad()
    def generate(
        self,
        enc_hidden: torch.Tensor,
        src_input_ids: torch.Tensor,
        src_attention_mask: Optional[torch.Tensor] = None,
        copy_source_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 40,
        top_p: float = 0.0,
        temperature: float = 1.0,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        allowed_num_token_ids: Optional[Iterable[int]] = None,
        digit_token_mask: Optional[torch.Tensor] = None,
        allowed_num_trie: Optional["AllowedNumTrie | list[AllowedNumTrie]"] = None,
        grammar: Optional["CallGrammar | list[CallGrammar]"] = None,
        use_cache: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Autoregressive greedy (top_p <= 0) or nucleus (0 < top_p < 1) generation.

        Args:
            enc_hidden: [B, S, 768] frozen ModernBERT-base hidden states.
            src_input_ids: [B, S] source token IDs.
            src_attention_mask: [B, S] 1 for valid tokens, 0 for padding.
            copy_source_mask: Optional [B, S] span the pointer-copy may read
                from (query tokens only, excluding the tool schema).
            max_new_tokens: Maximum number of tokens to generate.
            top_p: If <= 0, uses greedy argmax; otherwise nucleus sampling with top_p.
            temperature: Sampling temperature (used when top_p > 0).
            bos_token_id: Start token ID (defaults to cfg.bos_token_id).
            eos_token_id: Stop token ID (defaults to cfg.eos_token_id).
            allowed_num_token_ids: Optional collection of digit-bearing token IDs allowed
                (legacy bag-of-tokens mask). Requires digit_token_mask.
            digit_token_mask: Optional bool tensor [vocab_size] where True marks any
                digit-bearing token in the vocabulary.
            allowed_num_trie: Optional AllowedNumTrie (or list of B tries) enforcing
                exact contiguous numeric spans from source evidence.
            grammar: Optional CallGrammar (or list of B grammars) constraining the
                canonical call grammar. When complete, only EOS (or a further
                call) stays available.
            use_cache: If True (default), precomputes cross-attention K/V once and
                caches per-layer self-attention K/V across decode steps.

        Returns:
            dict with:
              - token_ids: [B, <= max_new_tokens] generated token IDs (excluding BOS)
              - p_copy_trace: [B, <= max_new_tokens] copy gate values per generated token
        """
        was_training = self.training
        self.eval()

        B = enc_hidden.shape[0]
        device = enc_hidden.device
        bos = self.cfg.bos_token_id if bos_token_id is None else bos_token_id
        eos = self.cfg.eos_token_id if eos_token_id is None else eos_token_id

        # Normalize allowed_num_trie to a per-batch list if provided
        tries: Optional[list[AllowedNumTrie]] = None
        if allowed_num_trie is not None:
            if isinstance(allowed_num_trie, list):
                assert len(allowed_num_trie) == B
                tries = allowed_num_trie
            else:
                assert B == 1, "Pass a list of AllowedNumTrie instances when batch_size > 1"
                tries = [allowed_num_trie]
            for tr in tries:
                tr.reset()

        # Normalize the call grammar to a per-batch list.
        grammars: Optional[list[CallGrammar]] = None
        if grammar is not None:
            if isinstance(grammar, list):
                assert len(grammar) == B
                grammars = grammar
            else:
                assert B == 1, "Pass a list of CallGrammar instances when batch_size > 1"
                grammars = [grammar]
            for gr in grammars:
                gr.reset()

        # Build legacy hard numeric block mask [V] if requested (and no trie supplied)
        blocked_mask: Optional[torch.Tensor] = None
        if tries is None and digit_token_mask is not None:
            blocked_mask = digit_token_mask.to(device=device, dtype=torch.bool).clone()
            if allowed_num_token_ids is not None:
                for tid in allowed_num_token_ids:
                    if 0 <= int(tid) < self.cfg.vocab_size:
                        blocked_mask[int(tid)] = False

        precomputed_cross_kv = self.precompute_encoder_kv(enc_hidden) if use_cache else None
        past_kv = None

        dec_ids = torch.full((B, 1), bos, dtype=torch.long, device=device)
        cur_ids = dec_ids
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        gen_tokens = []
        p_copy_steps = []

        for _ in range(max_new_tokens):
            if use_cache:
                out = self.forward(
                    enc_hidden=None,
                    src_input_ids=src_input_ids,
                    dec_input_ids=cur_ids,
                    src_attention_mask=src_attention_mask,
                    copy_source_mask=copy_source_mask,
                    past_kv=past_kv,
                    precomputed_cross_kv=precomputed_cross_kv,
                    use_cache=True,
                )
                past_kv = out["present_kv"]
            else:
                out = self.forward(
                    enc_hidden=enc_hidden,
                    src_input_ids=src_input_ids,
                    dec_input_ids=dec_ids,
                    src_attention_mask=src_attention_mask,
                    copy_source_mask=copy_source_mask,
                    use_cache=False,
                )

            probs = out["p_final"][:, -1, :]  # [B, V]
            step_p_copy = out["p_copy"][:, -1, 0]  # [B]

            # Apply contiguous numeric trie mask or legacy bag-of-tokens mask
            step_blocked: Optional[torch.Tensor] = None
            if tries is not None:
                step_blocked = torch.stack(
                    [tr.get_blocked_mask(device=device, eos_token_id=eos) for tr in tries],
                    dim=0,
                )  # [B, V]
                probs = probs.masked_fill(step_blocked, 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            elif blocked_mask is not None:
                probs = probs.masked_fill(blocked_mask.unsqueeze(0), 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            # Grammar mask is applied after the numeric mask so both constraints
            # must be satisfied when they are supplied together.
            if grammars is not None:
                grammar_blocked = torch.stack(
                    [
                        gr.get_blocked_mask(device=device, eos_token_id=eos)
                        for gr in grammars
                    ],
                    dim=0,
                )
                probs = probs.masked_fill(grammar_blocked, 0.0)
                empty = probs.sum(dim=-1) <= 0.0
                if bool(empty.any()):
                    # Never emit NaN: if the grammar and the model agree on
                    # nothing, terminate the affected rows.
                    probs = probs.clone()
                    probs[empty] = 0.0
                    if 0 <= eos < probs.shape[-1]:
                        probs[empty, eos] = 1.0
                    else:
                        probs[empty] = 1.0
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            if top_p is not None and top_p > 0.0:
                if temperature != 1.0 and temperature > 0.0:
                    logits = torch.log(probs.clamp(min=1e-12)) / temperature
                    probs = F.softmax(logits, dim=-1)
                    if step_blocked is not None:
                        probs = probs.masked_fill(step_blocked, 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    elif blocked_mask is not None:
                        probs = probs.masked_fill(blocked_mask.unsqueeze(0), 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    if grammars is not None:
                        probs = probs.masked_fill(grammar_blocked, 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
            else:
                next_tok = probs.argmax(dim=-1)

            next_tok = torch.where(finished, torch.full_like(next_tok, eos), next_tok)
            gen_tokens.append(next_tok)
            p_copy_steps.append(step_p_copy)

            if tries is not None:
                for b in range(B):
                    if not finished[b].item():
                        tries[b].advance(int(next_tok[b].item()))
            if grammars is not None:
                for b in range(B):
                    if not finished[b].item():
                        grammars[b].advance(int(next_tok[b].item()))

            if use_cache:
                cur_ids = next_tok.unsqueeze(1)
            else:
                dec_ids = torch.cat([dec_ids, next_tok.unsqueeze(1)], dim=1)

            finished = finished | (next_tok == eos)
            if finished.all():
                break

        if was_training:
            self.train()

        return {
            "token_ids": torch.stack(gen_tokens, dim=1) if gen_tokens else torch.empty((B, 0), dtype=torch.long, device=device),
            "p_copy_trace": torch.stack(p_copy_steps, dim=1) if p_copy_steps else torch.empty((B, 0), dtype=torch.float32, device=device),
        }

    def cq_footprint_estimate(
        self,
        emb_bits_per_param: float = 4.25,
        body_bits_per_param: float = 3.25,
        norm_bytes_per_param: float = 2.0,
    ) -> dict[str, float]:
        """Estimate exact disk footprint at emb=CQ4 (4.25 bpp) and body=CQ3 (3.25 bpp)."""
        emb_params = self.tok_emb.weight.numel()
        norm_and_bias_params = 0
        body_matrix_params = 0

        for name, p in self.named_parameters():
            if name == "tok_emb.weight":
                continue
            if p.ndim <= 1 or "norm" in name:
                norm_and_bias_params += p.numel()
            else:
                body_matrix_params += p.numel()

        total_params = emb_params + body_matrix_params + norm_and_bias_params
        emb_bytes = emb_params * (emb_bits_per_param / 8.0)
        body_bytes = body_matrix_params * (body_bits_per_param / 8.0) + norm_and_bias_params * norm_bytes_per_param
        total_bytes = emb_bytes + body_bytes
        total_mib = total_bytes / (1024.0 * 1024.0)

        return {
            "total_params": int(total_params),
            "emb_params": int(emb_params),
            "body_params": int(body_matrix_params + norm_and_bias_params),
            "emb_bytes": float(emb_bytes),
            "body_bytes": float(body_bytes),
            "total_bytes": float(total_bytes),
            "total_mib": float(total_mib),
        }


def build_digit_token_mask(tokenizer) -> torch.Tensor:
    """Return a bool tensor [len(tokenizer)] where True marks any digit-bearing token."""
    vocab_size = len(tokenizer)
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        if any(ch.isdigit() for ch in piece):
            mask[tid] = True
    return mask


class VocabNumericIndex:
    """Precomputed vocabulary index for fast AllowedNumTrie masking.

    Build once per tokenizer and share across all AllowedNumTrie instances.
    """

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.vocab_size = len(pieces)
        self.digit_token_ids: list[int] = []
        self.punct_or_digit_token_ids: list[int] = []
        self.digit_mask = torch.zeros(self.vocab_size, dtype=torch.bool)

        for tid, piece in enumerate(pieces):
            has_digit = any(ch.isdigit() for ch in piece)
            if has_digit:
                self.digit_token_ids.append(tid)
                self.punct_or_digit_token_ids.append(tid)
                self.digit_mask[tid] = True
            elif any(ch in ".," for ch in piece):
                self.punct_or_digit_token_ids.append(tid)

    @classmethod
    def from_tokenizer(cls, tokenizer) -> "VocabNumericIndex":
        vocab_size = len(tokenizer)
        pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in range(vocab_size)]
        return cls(pieces)


class AllowedNumTrie:
    """Character/token-level contiguous numeric span trie for 0% numeric hallucination.

    Extracts every exact numeric string (`\\d+(?:[.,]\\d+)*`) present in the source
    evidence (plus optional symbolically computed numbers) and tracks the active
    in-progress numeric prefix(es) during decoding.

    Guarantees:
    - Any generated digit sequence (including `.` / `,` inside a number) must be a
      valid prefix of at least one attested source number.
    - A non-digit boundary (or EOS) is only allowed if the in-progress number is
      empty or a complete attested source number.
    - Concatenating two separate source numbers (e.g. `12` and `34` -> `1234`) is
      strictly blocked.
    """

    def __init__(
        self,
        vocab_index: VocabNumericIndex,
        source_text: str = "",
        extra_numbers: Optional[Iterable[str]] = None,
    ) -> None:
        self.vocab = vocab_index
        self.allowed_numbers: set[str] = set(NUM_SPAN_RE.findall(source_text))
        if extra_numbers is not None:
            for num in extra_numbers:
                for m in NUM_SPAN_RE.findall(str(num)):
                    self.allowed_numbers.add(m)

        self.prefixes: set[str] = {""}
        for num in self.allowed_numbers:
            for i in range(1, len(num) + 1):
                self.prefixes.add(num[:i])

        self._states: set[str] = {""}

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer,
        source_text: str = "",
        extra_numbers: Optional[Iterable[str]] = None,
    ) -> "AllowedNumTrie":
        return cls(VocabNumericIndex.from_tokenizer(tokenizer), source_text, extra_numbers)

    def reset(self) -> None:
        self._states = {""}

    def _transition_piece(self, states: set[str], piece: str) -> set[str]:
        cur = states
        prefixes = self.prefixes
        complete = self.allowed_numbers
        for ch in piece:
            nxt: set[str] = set()
            if ch.isdigit():
                for st in cur:
                    cand = st + ch
                    if cand in prefixes:
                        nxt.add(cand)
            elif ch in ".,":
                for st in cur:
                    if st and st[-1].isdigit():
                        cand = st + ch
                        if cand in prefixes:
                            nxt.add(cand)
                        if st in complete:
                            nxt.add("")
                    elif st == "" or st in complete:
                        nxt.add("")
            else:
                for st in cur:
                    if st == "" or st in complete:
                        nxt.add("")
            cur = nxt
            if not cur:
                break
        return cur

    def can_finish(self) -> bool:
        return "" in self._states or any(st in self.allowed_numbers for st in self._states)

    def is_token_allowed(self, token_id: int, eos_token_id: Optional[int] = None) -> bool:
        if eos_token_id is not None and token_id == eos_token_id:
            return self.can_finish()
        piece = self.vocab.pieces[token_id]
        if not piece:
            return True
        return bool(self._transition_piece(self._states, piece))

    def get_blocked_mask(
        self,
        device: Optional[torch.device] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Return bool tensor [vocab_size] where True marks blocked tokens."""
        V = self.vocab.vocab_size
        can_end = self.can_finish()

        if can_end:
            # All non-digit, non-punct tokens trivially terminate to {""} and are valid.
            # Only digit-bearing (and `.`/`,` when mid-number) tokens need checking.
            blocked = torch.zeros(V, dtype=torch.bool)
            candidates = (
                self.vocab.digit_token_ids
                if self._states == {""}
                else self.vocab.punct_or_digit_token_ids
            )
            for tid in candidates:
                if not self._transition_piece(self._states, self.vocab.pieces[tid]):
                    blocked[tid] = True
        else:
            # Mid-incomplete-number: block everything by default, unblock only valid continuations.
            blocked = torch.ones(V, dtype=torch.bool)
            for tid in self.vocab.punct_or_digit_token_ids:
                if self._transition_piece(self._states, self.vocab.pieces[tid]):
                    blocked[tid] = False

        if eos_token_id is not None and 0 <= eos_token_id < V:
            blocked[eos_token_id] = not can_end

        if device is not None:
            blocked = blocked.to(device=device)
        return blocked

    def advance(self, token_id: int) -> None:
        if 0 <= token_id < self.vocab.vocab_size:
            piece = self.vocab.pieces[token_id]
            if piece:
                nxt = self._transition_piece(self._states, piece)
                if nxt:
                    self._states = nxt

    # -- pure helpers shared with CallGrammar (no mutation) -----------------
    def transition(self, states: set[str], piece: str) -> set[str]:
        """Return the numeric-prefix states after consuming ``piece``."""
        return self._transition_piece(set(states), piece)

    def accepts_end(self, states: set[str]) -> bool:
        """True when every in-progress number may terminate at a boundary."""
        return "" in states or any(st in self.allowed_numbers for st in states)


# ---------------------------------------------------------------------------
# Canonical call grammar
# ---------------------------------------------------------------------------

_WS_CHARS = " \t\r\n"


@dataclass(frozen=True)
class ToolParam:
    """One JSON-schema parameter offered to the call grammar."""

    name: str
    types: tuple[str, ...] = ("any",)
    enum: tuple = ()
    required: bool = False


@dataclass(frozen=True)
class ToolSpec:
    """One tool offered to the call grammar (its position is the ``@i`` index)."""

    name: str
    params: tuple[ToolParam, ...] = ()


@dataclass
class CallGrammarSpec:
    """Everything the call grammar needs: tools, vocabulary pieces, query text."""

    tools: list[ToolSpec]
    pieces: list[str]
    query_text: str = ""
    allow_exact_names: bool = True
    allow_none: bool = True
    eos_token_id: Optional[int] = None


def param_value_kind(param: Optional[ToolParam]) -> str:
    """Value kind of one parameter: any / literal / number / string."""
    if param is None:
        return "any"
    types = set(param.types)
    if param.enum:
        return "literal"
    if types and types <= {"boolean", "null"}:
        return "literal"
    if types and types <= {"integer", "number"}:
        return "number"
    if "string" in types and types <= {"string", "null"}:
        return "string"
    return "any"


def param_literal_set(param: Optional[ToolParam]) -> set[str]:
    """Accepted literal spellings for one parameter (repr and quoted str)."""
    if param is None:
        return set()
    values: tuple = param.enum
    types = set(param.types)
    if not values and types <= {"boolean", "null"}:
        values = ((True, False, None) if "null" in types else (True, False))
    elif not values and types <= {"null"}:
        values = (None,)
    lits: set[str] = set()
    for value in values:
        lits.add(repr(value))
        if isinstance(value, str):
            lits.add('"%s"' % value.replace("\\", "\\\\").replace('"', '\\"'))
    return lits


@dataclass(frozen=True)
class _GState:
    """Immutable grammar state; a transition returns a new state or None."""

    phase: str
    buf: str = ""
    fn: str = ""
    tool: int = -1
    key: str = ""
    used: tuple[str, ...] = ()
    param: str = ""
    val: str = ""
    num: tuple[str, ...] = ("",)
    quote: str = ""
    esc: bool = False
    depth: int = 0
    started: bool = False
    calls: int = 0
    ws_run: int = 0


class CallGrammar:
    """Token-level FSM for the canonical call grammar.

    The five public phases are::

        EXPECT_CALL_OR_NONE -> EXPECT_FN -> EXPECT_KEY_OR_CLOSE
        -> EXPECT_VAL(param_type) -> EXPECT_NEXT_OR_END -> ...

    Internal sub-phases (literal matching, ``=`` after a key, ``</call>`` tail)
    all belong to one of those five. The grammar masks, at every step:

    - function names to the offered tools (compact ``@0..@k-1`` and/or exact),
    - parameter keys to unused params of the selected tool,
    - values by type (enum / bool / null literals, query-only numbers),
    - ``)`` until every required parameter is present.

    The vocabulary is a list of decoded token pieces (``tokenizer.decode([i])``),
    so multi-character tokens are consumed character by character.
    """

    PHASES = (
        "EXPECT_CALL_OR_NONE",
        "EXPECT_FN",
        "EXPECT_KEY_OR_CLOSE",
        "EXPECT_VAL",
        "EXPECT_NEXT_OR_END",
    )

    _PHASE_MAP = {
        "start": 0, "start_lit": 0, "none_done": 0, "after_block": 0,
        "next_call_lit": 0,
        "after_call": 1, "fn": 1,
        "key_or_close": 2, "key": 2,
        "after_eq": 3, "val_literal": 3, "val_number": 3, "val_string": 3,
        "val_after": 3, "val_any": 3,
        "next_or_end": 4, "close_lit": 4,
    }

    def __init__(self, spec: CallGrammarSpec) -> None:
        self.spec = spec
        self.pieces = list(spec.pieces)
        self.vocab_index = VocabNumericIndex(self.pieces)
        self.num_trie = AllowedNumTrie(self.vocab_index, source_text=spec.query_text)
        self.tools = list(spec.tools)
        self.fn_literals: dict[str, int] = {}
        for i, tool in enumerate(self.tools):
            self.fn_literals["@%d" % i] = i
        if spec.allow_exact_names:
            for i, tool in enumerate(self.tools):
                if tool.name and tool.name not in self.fn_literals:
                    self.fn_literals[tool.name] = i
        self._params_by_tool = [
            {p.name: p for p in tool.params} for tool in self.tools
        ]
        self.state = _GState("start")

    # -- public API ---------------------------------------------------------
    def reset(self) -> None:
        self.state = _GState("start")

    @property
    def phase_name(self) -> str:
        """One of the five public grammar phases."""
        return self.PHASES[self._PHASE_MAP.get(self.state.phase, 0)]

    def is_complete(self) -> bool:
        return self.state.phase in ("none_done", "after_block")

    def advance(self, token_id: int) -> None:
        if 0 <= token_id < len(self.pieces):
            piece = self.pieces[token_id]
            if piece:
                nxt = self._consume(self.state, piece)
                if nxt is not None:
                    self.state = nxt

    def get_blocked_mask(
        self,
        device: Optional[torch.device] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Bool tensor [V]; True marks a token the grammar blocks."""
        V = len(self.pieces)
        blocked = torch.ones(V, dtype=torch.bool)
        for tid, piece in enumerate(self.pieces):
            if not piece:
                continue
            if self._consume(self.state, piece) is not None:
                blocked[tid] = False
        eos = self.spec.eos_token_id if eos_token_id is None else eos_token_id
        if eos is not None and 0 <= eos < V:
            blocked[eos] = not self.is_complete()
        if device is not None:
            blocked = blocked.to(device=device)
        return blocked

    def allowed_token_ids(
        self, eos_token_id: Optional[int] = None
    ) -> list[int]:
        mask = self.get_blocked_mask(eos_token_id=eos_token_id)
        return [int(i) for i in (~mask).nonzero(as_tuple=False).flatten().tolist()]

    # -- state helpers ------------------------------------------------------
    def _params(self, st: _GState) -> tuple[ToolParam, ...]:
        if 0 <= st.tool < len(self.tools):
            return self.tools[st.tool].params
        return ()

    def _unused_params(self, st: _GState) -> list[ToolParam]:
        return [p for p in self._params(st) if p.name not in st.used]

    def _required_ok(self, st: _GState) -> bool:
        return all(p.name in st.used for p in self._params(st) if p.required)

    def _param(self, st: _GState) -> Optional[ToolParam]:
        if 0 <= st.tool < len(self.tools):
            return self._params_by_tool[st.tool].get(st.param)
        return None

    @staticmethod
    def _value_kind(param: Optional[ToolParam]) -> str:
        return param_value_kind(param)

    def _literal_set(self, param: Optional[ToolParam]) -> set[str]:
        return param_literal_set(param)

    def _consume(self, st: _GState, text: str) -> Optional[_GState]:
        cur: Optional[_GState] = st
        for ch in text:
            if cur is None:
                return None
            cur = self._step(cur, ch)
        return cur

    # -- character-level transitions ---------------------------------------
    def _step(self, st: _GState, ch: str) -> Optional[_GState]:
        ph = st.phase

        # Structural whitespace runs are capped at one character. Without this
        # cap a model that likes spaces can loop forever in a state that allows
        # whitespace (e.g. right after "<call>"). Inside string/any values
        # whitespace is content and is left alone.
        if ph not in ("val_string", "val_any"):
            if ch in _WS_CHARS:
                if st.ws_run >= 1:
                    return None
                st = replace(st, ws_run=st.ws_run + 1)
            elif st.ws_run:
                st = replace(st, ws_run=0)

        if ph == "start":
            if ch in _WS_CHARS:
                return st
            if ch == "<":
                return replace(st, phase="start_lit", buf="<")
            return None

        if ph == "start_lit":
            cand = st.buf + ch
            options = ("<call>", "<none>") if self.spec.allow_none else ("<call>",)
            if not any(o.startswith(cand) for o in options):
                return None
            if cand == "<call>":
                return _GState("after_call")
            if cand == "<none>":
                return _GState("none_done")
            return replace(st, buf=cand)

        if ph == "none_done":
            return st if ch in _WS_CHARS else None

        if ph == "after_call":
            if ch in _WS_CHARS:
                return st
            return self._step(_GState("fn"), ch)

        if ph == "fn":
            if ch == "(":
                if st.fn in self.fn_literals:
                    return _GState("key_or_close", tool=self.fn_literals[st.fn])
                return None
            cand = st.fn + ch
            if any(lit.startswith(cand) for lit in self.fn_literals):
                return replace(st, fn=cand)
            return None

        if ph == "key_or_close":
            if ch in _WS_CHARS:
                return st
            if ch == ")":
                if self._required_ok(st):
                    return _GState("close_lit", calls=st.calls)
                return None
            if any(p.name.startswith(ch) for p in self._unused_params(st)):
                return replace(st, phase="key", key=ch)
            return None

        if ph == "key":
            if ch == "=":
                if st.key and st.key not in st.used and st.key in self._params_by_tool[st.tool]:
                    return _GState(
                        "after_eq",
                        tool=st.tool,
                        used=st.used + (st.key,),
                        param=st.key,
                        calls=st.calls,
                    )
                return None
            cand = st.key + ch
            if any(p.name.startswith(cand) for p in self._unused_params(st)):
                return replace(st, key=cand)
            return None

        if ph == "after_eq":
            param = self._param(st)
            kind = self._value_kind(param)
            return self._step(
                replace(
                    st,
                    phase="val_" + kind,
                    val="",
                    num=("",),
                    quote="",
                    esc=False,
                    depth=0,
                    started=False,
                ),
                ch,
            )

        if ph == "val_literal":
            lits = self._literal_set(self._param(st))
            cand = st.val + ch
            if any(lit.startswith(cand) for lit in lits):
                return replace(st, val=cand)
            if st.val in lits and ch in _WS_CHARS:
                return replace(st, phase="next_or_end", val="")
            if st.val in lits and ch in ",)":
                return self._step(replace(st, phase="next_or_end", val=""), ch)
            return None

        if ph == "val_number":
            if ch.isdigit():
                nxt = self.num_trie.transition(set(st.num), ch)
                if not nxt:
                    return None
                return replace(st, num=tuple(sorted(nxt)), val=st.val + ch)
            if ch in ".,":
                nxt = {s for s in self.num_trie.transition(set(st.num), ch) if s}
                if nxt:
                    return replace(st, num=tuple(sorted(nxt)), val=st.val + ch)
            if ch == "-" and st.val == "":
                return replace(st, val="-")
            has_digits = bool(st.val.strip("-"))
            if ch in _WS_CHARS and has_digits and self.num_trie.accepts_end(set(st.num)):
                return replace(st, phase="next_or_end", num=("",), val="")
            if ch in ",)" and has_digits and self.num_trie.accepts_end(set(st.num)):
                return self._step(replace(st, phase="next_or_end", num=("",), val=""), ch)
            return None

        if ph == "val_string":
            if not st.quote:
                if ch in "'\"":
                    return replace(st, quote=ch, val=ch)
                return None
            if st.esc:
                return replace(st, esc=False, val=st.val + ch)
            if ch == "\\":
                return replace(st, esc=True, val=st.val + ch)
            if ch == st.quote:
                return replace(st, phase="val_after", val=st.val + ch, quote="")
            return replace(st, val=st.val + ch)

        if ph == "val_after":
            if ch in _WS_CHARS:
                return replace(st, phase="next_or_end", val="")
            if ch in ",)":
                return self._step(replace(st, phase="next_or_end", val=""), ch)
            return None

        if ph == "val_any":
            if st.quote:
                if st.esc:
                    return replace(st, esc=False)
                if ch == "\\":
                    return replace(st, esc=True)
                if ch == st.quote:
                    return replace(st, quote="")
                return st
            if ch in "'\"":
                return replace(st, quote=ch, started=True)
            if ch in "([{":
                return replace(st, depth=st.depth + 1, started=True)
            if ch in ")]}":
                if st.depth > 0:
                    return replace(st, depth=st.depth - 1, started=True)
                if ch == ")" and st.started:
                    return self._step(replace(st, phase="next_or_end"), ch)
                return None
            if st.depth > 0:
                return replace(st, started=True)
            if ch in _WS_CHARS or ch == ",":
                if not st.started:
                    return None
                return self._step(replace(st, phase="next_or_end"), ch)
            return replace(st, started=True)

        if ph == "next_or_end":
            if ch in _WS_CHARS:
                return st
            if ch == ",":
                if self._unused_params(st):
                    return replace(st, phase="key_or_close", key="")
                return None
            if ch == ")":
                if self._required_ok(st):
                    return _GState("close_lit", calls=st.calls)
                return None
            return None

        if ph == "close_lit":
            if not st.buf:
                if ch in _WS_CHARS:
                    return st
                if ch == "<":
                    return replace(st, buf="<")
                return None
            cand = st.buf + ch
            if not "</call>".startswith(cand):
                return None
            if cand == "</call>":
                return _GState("after_block", calls=st.calls + 1)
            return replace(st, buf=cand)

        if ph == "after_block":
            if ch in _WS_CHARS:
                return st
            if ch == "<":
                return replace(st, phase="next_call_lit", buf="<")
            return None

        if ph == "next_call_lit":
            cand = st.buf + ch
            if not "<call>".startswith(cand):
                return None
            if cand == "<call>":
                return _GState("after_call", calls=st.calls)
            return replace(st, buf=cand)

        return None
