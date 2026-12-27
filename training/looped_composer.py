"""Looped T5 composer (V1): T5-small encoder + I/R/O decoder blocks.

Decoder blocks are the T5-small decoder split into:
  I (input) block = layers 0..1
  R (shared recurrent) block = layers 2..3, applied k times (k=1..4)
  O (output) block = layers 4..5
At k=1 the layer order is exactly T5-small's 6 decoder layers, so the model
reproduces T5 logits before any conditioning is enabled (zero-init).

Dory2.0-style additions:
  * h_in re-injection into the loop state (s~ = s + h_in);
  * loop conditioning: sinusoidal (tau=i/k, kappa=k/K) -> MLP -> per-layer
    scale/shift, zero-init (identity at start);
  * optional adaptive-delta gate (disabled by default; add only if k>1
    degrades after plain conditioning).

Torch is used ONLY for offline training/export. Serving uses a CPU runtime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM
from transformers.models.t5.modeling_t5 import T5Block


@dataclass
class LoopConfig:
    base_model: str = "google-t5/t5-small"
    input_layers: int = 2
    recurrent_layers: int = 2
    output_layers: int = 2
    max_loops: int = 4
    cond_dim: int = 256
    use_conditioning: bool = True
    use_adaptive_delta: bool = False
    use_reinject: bool = True


def _sinusoidal(scalar: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=scalar.device, dtype=torch.float32)
        * (-math.log(10000.0) / max(half - 1, 1)))
    args = scalar.float().unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class LoopedT5Composer(nn.Module):
    def __init__(self, base: nn.Module, config: Optional[LoopConfig] = None):
        super().__init__()
        self.cfg = config or LoopConfig()
        self.base = base
        self.config = base.config
        dec = base.decoder
        n = len(dec.block)
        i_n = self.cfg.input_layers
        r_n = self.cfg.recurrent_layers
        o_n = self.cfg.output_layers
        if i_n + r_n + o_n != n:
            raise ValueError("block split %d+%d+%d != %d decoder layers" %
                             (i_n, r_n, o_n, n))
        self.input_blocks = nn.ModuleList(list(dec.block[:i_n]))
        self.recurrent_blocks = nn.ModuleList(list(dec.block[i_n:i_n + r_n]))
        self.output_blocks = nn.ModuleList(list(dec.block[i_n + r_n:]))
        self.final_layer_norm = dec.final_layer_norm
        self.dropout = dec.dropout
        self.embed_tokens = dec.embed_tokens
        self.lm_head = base.lm_head
        self.shared = base.shared
        self.d_model = self.config.d_model
        d = self.cfg.cond_dim
        self.use_conditioning = self.cfg.use_conditioning
        if self.use_conditioning:
            self.cond_mlp = nn.Sequential(
                nn.Linear(128, d), nn.ReLU(), nn.Linear(d, d))
            self.r_scale = nn.ModuleList([nn.Linear(d, self.d_model) for _ in self.recurrent_blocks])
            self.r_shift = nn.ModuleList([nn.Linear(d, self.d_model) for _ in self.recurrent_blocks])
            self.o_scale = nn.ModuleList([nn.Linear(d, self.d_model) for _ in self.output_blocks])
            self.o_shift = nn.ModuleList([nn.Linear(d, self.d_model) for _ in self.output_blocks])
            for layer in list(self.r_scale) + list(self.r_shift) + list(self.o_scale) + list(self.o_shift):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        if self.cfg.use_adaptive_delta:
            self.r_gate = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in self.recurrent_blocks])
            # Near-identity start: sigmoid(-6) ~= 0.0025, so k=1 starts close
            # to the base T5 path before the gate learns loop corrections.
            for gate in self.r_gate:
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, -6.0)

    # -- conditioning
    def _condition(self, loop_idx: int, k: int) -> torch.Tensor:
        tau = torch.tensor([loop_idx / float(k)], device=self.shared.weight.device)
        kappa = torch.tensor([k / float(self.cfg.max_loops)], device=self.shared.weight.device)
        feat = torch.cat([_sinusoidal(tau, 64), _sinusoidal(kappa, 64)], dim=-1)
        return self.cond_mlp(feat).squeeze(0)

    def _apply_cond(self, hidden, c, scale_layer, shift_layer):
        sc = scale_layer(c).to(hidden.dtype)
        sh = shift_layer(c).to(hidden.dtype)
        return hidden * (1.0 + sc) + sh

    # -- masks
    def _masks(self, attention_mask, decoder_attention_mask, enc_len, dec_len, dtype, device):
        min_dtype = torch.finfo(dtype).min
        causal = torch.full((dec_len, dec_len), min_dtype, dtype=dtype, device=device).triu(1)
        causal = causal.unsqueeze(0).unsqueeze(0)
        if decoder_attention_mask is not None:
            pad = (1.0 - decoder_attention_mask.to(dtype)).unsqueeze(1).unsqueeze(2) * min_dtype
            dec_mask = causal + pad
        else:
            dec_mask = causal
        if attention_mask is not None:
            enc_pad = (1.0 - attention_mask.to(dtype)).unsqueeze(1).unsqueeze(2) * min_dtype
            enc_mask = enc_pad
        else:
            enc_mask = None
        return dec_mask, enc_mask

    # -- decoder only forward (encoder hidden states provided)
    def decode(self, encoder_hidden_states, decoder_input_ids, attention_mask=None,
               encoder_attention_mask=None, decoder_attention_mask=None, k: int = 1):
        k = max(1, min(int(k), self.cfg.max_loops))
        hidden = self.embed_tokens(decoder_input_ids)
        hidden = self.dropout(hidden)
        bsz, dec_len = decoder_input_ids.shape
        enc_len = encoder_hidden_states.shape[1]
        dec_mask, enc_mask = self._masks(
            encoder_attention_mask, decoder_attention_mask, enc_len, dec_len,
            hidden.dtype, hidden.device)
        first_attn = self.input_blocks[0].layer[0].SelfAttention
        position_bias = first_attn.compute_bias(dec_len, dec_len, device=hidden.device)

        def run_block(block, x, scale=None, shift=None):
            if self.use_conditioning and scale is not None:
                x = self._apply_cond(x, scale, shift[0], shift[1])
            out, pb, _ = block(
                x, attention_mask=dec_mask, position_bias=position_bias,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=enc_mask,
                encoder_decoder_position_bias=None, cache=None)
            return out

        for blk in self.input_blocks:
            hidden = run_block(blk, hidden)
        state = hidden
        h_in = hidden  # input-block output, re-injected before extra loops
        last_c = None
        for i in range(1, k + 1):
            c = self._condition(i, k) if self.use_conditioning else None
            last_c = c
            s_tilde = state + h_in if (self.cfg.use_reinject and i > 1) else state
            r_in = s_tilde
            for j, blk in enumerate(self.recurrent_blocks):
                if self.use_conditioning:
                    r_in = run_block(blk, r_in, c, (self.r_scale[j], self.r_shift[j]))
                else:
                    r_in = run_block(blk, r_in)
            r_i = r_in
            if self.cfg.use_adaptive_delta:
                gate = self.r_gate[len(self.recurrent_blocks) - 1]
                beta = torch.sigmoid(gate(s_tilde))
                state = s_tilde + beta * (r_i - state)
            else:
                state = r_i
        h_out = state
        for j, blk in enumerate(self.output_blocks):
            if self.use_conditioning:
                h_out = run_block(blk, h_out, last_c, (self.o_scale[j], self.o_shift[j]))
            else:
                h_out = run_block(blk, h_out)
        h_out = self.final_layer_norm(h_out)
        h_out = self.dropout(h_out)
        if self.config.tie_word_embeddings:
            h_out = h_out * (self.d_model ** -0.5)
        logits = self.lm_head(h_out)
        return logits

    def forward(self, input_ids, attention_mask=None, decoder_input_ids=None, k: int = 1,
                decoder_attention_mask=None):
        enc = self.base.encoder(input_ids=input_ids, attention_mask=attention_mask)
        enc_h = enc.last_hidden_state
        return self.decode(enc_h, decoder_input_ids,
                           encoder_attention_mask=attention_mask,
                           decoder_attention_mask=decoder_attention_mask, k=k)

    # -- training loss
    def loss(self, input_ids, attention_mask, labels, k: int = 1):
        pad = self.config.pad_token_id if self.config.pad_token_id is not None else 0
        dec_in = torch.full_like(labels, pad)
        dec_in[:, 0] = pad
        if labels.shape[1] > 1:
            dec_in[:, 1:] = labels[:, :-1].masked_fill(labels[:, :-1] < 0, pad)
        dec_mask = (labels >= 0).long()
        logits = self.forward(input_ids, attention_mask, dec_in, k=k,
                              decoder_attention_mask=dec_mask)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               labels.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def greedy_generate(self, input_ids, attention_mask, k: int = 1,
                        max_new_tokens: int = 128):
        self.eval()
        pad = self.config.pad_token_id if self.config.pad_token_id is not None else 0
        eos = self.config.eos_token_id
        enc = self.base.encoder(input_ids=input_ids, attention_mask=attention_mask)
        enc_h = enc.last_hidden_state
        dec = torch.full((input_ids.shape[0], 1), pad, dtype=torch.long,
                         device=input_ids.device)
        for _ in range(max_new_tokens):
            logits = self.decode(enc_h, dec, encoder_attention_mask=attention_mask, k=k)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            dec = torch.cat([dec, nxt], dim=1)
            if eos is not None and bool((nxt == eos).all()):
                break
        return dec

    @torch.no_grad()
    def sample_generate(self, input_ids, attention_mask, k: int = 1,
                        max_new_tokens: int = 96, temperature: float = 1.0):
        """Sample tokens from the student (used by depth distillation)."""
        self.eval()
        pad = self.config.pad_token_id if self.config.pad_token_id is not None else 0
        eos = self.config.eos_token_id
        enc = self.base.encoder(input_ids=input_ids, attention_mask=attention_mask)
        enc_h = enc.last_hidden_state
        dec = torch.full((input_ids.shape[0], 1), pad, dtype=torch.long,
                         device=input_ids.device)
        for _ in range(max_new_tokens):
            logits = self.decode(enc_h, dec, encoder_attention_mask=attention_mask, k=k)
            probs = torch.softmax(logits[:, -1].float() / max(temperature, 1e-5), dim=-1)
            nxt = torch.multinomial(probs, 1)
            dec = torch.cat([dec, nxt], dim=1)
            if eos is not None and bool((nxt == eos).all()):
                break
        return dec

    def save(self, path: str):
        torch.save({
            "format": "looped_t5_composer_v1",
            "base_model": self.cfg.base_model,
            "loop_config": {
                "max_loops": self.cfg.max_loops,
                "cond_dim": self.cfg.cond_dim,
                "use_conditioning": self.cfg.use_conditioning,
                "use_adaptive_delta": self.cfg.use_adaptive_delta,
                "use_reinject": self.cfg.use_reinject,
                "input_layers": self.cfg.input_layers,
                "recurrent_layers": self.cfg.recurrent_layers,
                "output_layers": self.cfg.output_layers,
            },
            "state_dict": self.state_dict(),
        }, path)


def load_looped(path: str, device: str = "cpu", local_files_only: bool = True):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    lc = LoopConfig(base_model=ck.get("base_model", "google-t5/t5-small"),
                    **ck.get("loop_config", {}))
    base = AutoModelForSeq2SeqLM.from_pretrained(lc.base_model, local_files_only=local_files_only)
    model = LoopedT5Composer(base, lc)
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    # conditioning modules may be absent in a base-T5 init checkpoint
    model.to(device)
    return model, (missing, unexpected)


__all__ = ["LoopConfig", "LoopedT5Composer", "load_looped"]
