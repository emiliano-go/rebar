"""Pointer-copy generative head: decoder, cross-attention and copy gate.

Extracted from ``model/pointer_copy_gen_head.py``.  The numeric-span trie and
the call grammar live in :mod:`model.pcg_numeric` and
:mod:`model.pcg_call_grammar`; the public module re-exports them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

#: Clamp floor for probability renormalisation (keeps a masked row finite).
_PROB_EPS = 1e-12
#: Floor for the pointer-copy span denominator.
_DENOM_EPS = 1e-9
#: Floor inside the NLL log so a zero target probability stays finite.
_NLL_EPS = 1e-9
#: Additive mask value that drives an attention score to zero.
_SCORE_FLOOR = -1e9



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
    # "task" uses the v2 [TASK: ...] prompt; "style" uses [STYLE: ...].
    prompt_style: str = "task"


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
            scores = scores.masked_fill(mask, _SCORE_FLOOR)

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
                copy_weights / denom.clamp(min=_DENOM_EPS),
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
            nll = -torch.log(target_probs + _NLL_EPS)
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
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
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
            repetition_penalty: Divide the probability of already generated
                tokens by this factor before choosing the next token. 1.0 is off.
            no_repeat_ngram_size: If greater than 0, forbid any next token that
                would repeat an n-gram already generated in this sequence.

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
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)
            elif blocked_mask is not None:
                probs = probs.masked_fill(blocked_mask.unsqueeze(0), 0.0)
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)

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
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)

            if repetition_penalty and repetition_penalty != 1.0 and gen_tokens:
                for b in range(B):
                    hist = {int(t[b].item()) for t in gen_tokens}
                    if hist:
                        ids = torch.tensor(
                            sorted(hist), device=device, dtype=torch.long)
                        probs[b, ids] = probs[b, ids] / float(repetition_penalty)
                probs = probs / probs.sum(
                    dim=-1, keepdim=True).clamp(min=_PROB_EPS)

            if no_repeat_ngram_size and no_repeat_ngram_size > 0 \
                    and len(gen_tokens) >= no_repeat_ngram_size - 1:
                n = int(no_repeat_ngram_size)
                for b in range(B):
                    hist = [bos] + [int(t[b].item()) for t in gen_tokens]
                    prefix = tuple(hist[-(n - 1):])
                    forbidden = set()
                    for i in range(0, len(hist) - (n - 1)):
                        if tuple(hist[i:i + n - 1]) == prefix:
                            forbidden.add(hist[i + n - 1])
                    forbidden.discard(eos)
                    if forbidden:
                        ids = torch.tensor(
                            sorted(forbidden), device=device, dtype=torch.long)
                        probs[b, ids] = 0.0
                probs = probs / probs.sum(
                    dim=-1, keepdim=True).clamp(min=_PROB_EPS)

            if top_p is not None and top_p > 0.0:
                if temperature != 1.0 and temperature > 0.0:
                    logits = torch.log(probs.clamp(min=_PROB_EPS)) / temperature
                    probs = F.softmax(logits, dim=-1)
                    if step_blocked is not None:
                        probs = probs.masked_fill(step_blocked, 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)
                    elif blocked_mask is not None:
                        probs = probs.masked_fill(blocked_mask.unsqueeze(0), 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)
                    if grammars is not None:
                        probs = probs.masked_fill(grammar_blocked, 0.0)
                        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=_PROB_EPS)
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
