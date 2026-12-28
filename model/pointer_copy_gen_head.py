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

The implementation is split into three cohesive modules; this module keeps the
historical import surface:

- :mod:`model.pcg_model` - config, decoder layers, attention and the head.
- :mod:`model.pcg_numeric` - vocabulary numeric index and the numeric-span trie.
- :mod:`model.pcg_call_grammar` - the canonical call-grammar FSM.
"""

from __future__ import annotations

from model.pcg_call_grammar import (
    CallGrammar,
    CallGrammarSpec,
    ToolParam,
    ToolSpec,
    _GState,
    _WS_CHARS,
    param_literal_set,
    param_value_kind,
)
from model.pcg_model import (
    CausalSelfAttention,
    CrossAttention,
    DecoderLayer,
    PointerCopyConfig,
    PointerCopyGenHead,
    RMSNorm,
    SwiGLU,
    _apply_rope,
    _build_rope_cache,
)
from model.pcg_numeric import (
    NUM_SPAN_RE,
    AllowedNumTrie,
    VocabNumericIndex,
    build_digit_token_mask,
)

__all__ = [
    "AllowedNumTrie",
    "CallGrammar",
    "CallGrammarSpec",
    "CausalSelfAttention",
    "CrossAttention",
    "DecoderLayer",
    "NUM_SPAN_RE",
    "PointerCopyConfig",
    "PointerCopyGenHead",
    "RMSNorm",
    "SwiGLU",
    "ToolParam",
    "ToolSpec",
    "VocabNumericIndex",
    "build_digit_token_mask",
    "param_literal_set",
    "param_value_kind",
]
