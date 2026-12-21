"""ConvByte-Stem prototype for the shipped 3.08M Rebar arm.

Candidate (super-transformers INDEX, #6): a depthwise causal convolution
(k=3-5) before attention supplies local n-gram features cheaply.

Two placements are implemented so they can be ablated:

  stem      one conv applied to the token stream once, after the input
            embedding (and the slow-path / index additions), before block 0.
  block     one conv applied before each block's attention, i.e. inside the
            residual stream eight times.

The conv is residual and identity at graft: its weights are zero-initialised
and the per-channel output scale starts at one, so an untrained stem returns x
exactly (bit-identical logits).  A zero-initialised *scale* would block the
gradient into the conv weights; zero-initialised weights do not.

Streaming: the stem keeps the last (k-1)*dilation input vectors per conv layer
so a causal conv over a tile boundary or a decode step sees the same history
as a single pass over the whole sequence.  The buffers ride the model's
existing state/state_out dict under ``conv_bufs``.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_MODEL = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "model"))
if _MODEL not in sys.path:
    sys.path.insert(0, _MODEL)

from v5 import RebarBlock5  # noqa: E402
from v6 import Rebar6  # noqa: E402


class ConvStem(nn.Module):
    """Stack of depthwise causal convs with a per-channel residual scale.

    kernel:       conv width (3-5 in the candidate)
    dilations:    one conv per dilation; (1,) is a plain local stem
    act:          silu on the conv output (the residual branch), or none
    """

    def __init__(self, d: int, kernel: int = 3, dilations=(1,), act: str = "silu"):
        super().__init__()
        self.d = int(d)
        self.kernel = int(kernel)
        self.dilations = tuple(int(x) for x in dilations)
        self.act_name = act
        self.convs = nn.ModuleList([
            nn.Conv1d(self.d, self.d, self.kernel, groups=self.d,
                      dilation=dl, bias=False)
            for dl in self.dilations])
        with torch.no_grad():
            for c in self.convs:
                nn.init.zeros_(c.weight)
        self.scale = nn.Parameter(torch.ones(self.d))
        self.history = max((self.kernel - 1) * dl for dl in self.dilations)

    def extra_repr(self) -> str:
        return (f"d={self.d}, kernel={self.kernel}, "
                f"dilations={self.dilations}, history={self.history}")

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _act(self, x):
        return F.silu(x) if self.act_name == "silu" else x

    def fresh_bufs(self, B: int, dtype, device):
        return torch.zeros(B, self.history, self.d, dtype=dtype, device=device)

    def stream(self, x, buf=None):
        """x: (B, T, d) -> (x + scale * sum_i act(conv_i(x)), new buf).

        The convs are parallel branches over the same input (an inception
        stem), so one shared history buffer of ``history`` vectors is enough.
        buf is None at a stream head and is the tensor returned by the
        previous call otherwise; a causal conv over a tile join or a decode
        step then sees exactly the history a single pass would have seen.
        """
        B, T, _ = x.shape
        if buf is None:
            buf = self.fresh_bufs(B, x.dtype, x.device)
        seq = torch.cat([buf, x], dim=1) if buf.shape[1] else x
        feat = None
        for conv, dl in zip(self.convs, self.dilations):
            z = conv(F.pad(seq.transpose(1, 2), ((self.kernel - 1) * dl, 0)))
            term = self._act(z.transpose(1, 2)[:, -T:])
            feat = term if feat is None else feat + term
        new = seq[:, seq.shape[1] - self.history:] if self.history else seq[:, :0]
        return x + self.scale * feat, new


class ConvStemRebar(Rebar6):
    """Rebar6 with an optional stem conv and/or per-block pre-attention conv.

    The grafted modules are registered under ``conv_stem`` and on each block as
    ``pre_conv``.  There is deliberately no class-level default of those names:
    an nn.Module resolves a submodule through ``__getattr__`` only when normal
    lookup fails, so a class attribute ``conv_stem = None`` would shadow the
    registered module forever.
    """

    def forward(self, ids, *args, **kw):
        state = kw.get("state")
        state_out = kw.get("state_out")
        self._conv_bufs = None if not state else state.get("conv_bufs")
        self._block_bufs = None if not state else state.get("block_conv_bufs")
        proxy = {} if state_out is not None else None
        if proxy is not None:
            kw["state_out"] = proxy
        out = super().forward(ids, *args, **kw)
        if proxy is not None:
            if self._conv_bufs is not None:
                proxy["conv_bufs"] = self._conv_bufs.detach()
            if self._block_bufs is not None:
                proxy["block_conv_bufs"] = [
                    None if b is None else b.detach() for b in self._block_bufs]
            state_out.update(proxy)
        return out

    def _tile_embed(self, S, t0, t1, emb_override, persistent_index):
        x = super()._tile_embed(S, t0, t1, emb_override, persistent_index)
        stem = getattr(self, "conv_stem", None)
        if stem is not None:
            x, self._conv_bufs = stem.stream(x, self._conv_bufs)
        return x

    def _tile_blocks(self, S, x, t0, t1, pos_off):
        # Per-block convs are applied inside ConvBlock5.forward; this hook only
        # seeds each block's streaming buffer from the call-level state.
        if getattr(self, "block_convs", None):
            for li, blk in enumerate(self.blocks):
                blk._buf = None if self._block_bufs is None else self._block_bufs[li]
        out = super()._tile_blocks(S, x, t0, t1, pos_off)
        if getattr(self, "block_convs", None):
            self._block_bufs = [blk._buf for blk in self.blocks]
        return out


class ConvBlock5(RebarBlock5):
    """v5 block with a depthwise causal conv applied to x before attention."""

    def forward(self, x, *args, **kw):
        conv = getattr(self, "pre_conv", None)
        if conv is not None:
            x, self._buf = conv.stream(x, getattr(self, "_buf", None))
        return super().forward(x, *args, **kw)


def install(model, placement: str = "stem", kernel: int = 3,
            dilations=(1,), act: str = "silu"):
    """Return the same weights with a conv stem grafted on.

    placement: "stem" (once, before block 0) or "block" (before every block's
    attention).  Nothing is trained here; the conv starts as exact identity.
    """
    if placement == "stem":
        model.__class__ = ConvStemRebar
        model.conv_stem = ConvStem(model.d, kernel=kernel,
                                  dilations=tuple(dilations), act=act)
    elif placement == "block":
        model.__class__ = ConvStemRebar
        model.block_convs = True
        for blk in model.blocks:
            blk.__class__ = ConvBlock5
            blk.pre_conv = ConvStem(model.d, kernel=kernel,
                                   dilations=tuple(dilations), act=act)
            blk._buf = None
    else:
        raise ValueError(f"placement must be stem|block, got {placement!r}")
    return model


def stem_params(model):
    """Every parameter the graft added (for the optimizer's conv group)."""
    out = []
    stem = getattr(model, "conv_stem", None)
    if stem is not None:
        out += list(stem.parameters())
    if getattr(model, "block_convs", None):
        for blk in model.blocks:
            out += list(blk.pre_conv.parameters())
    return out


def n_stem_params(model) -> int:
    return sum(p.numel() for p in stem_params(model))


def set_fixed_kernel(model, kind: str = "uniform"):
    """Install a hand-set (untrained) kernel for the inference-time ablation."""
    if getattr(model, "conv_stem", None) is None:
        raise ValueError("set_fixed_kernel needs a stem placement")
    with torch.no_grad():
        for conv in model.conv_stem.convs:
            k = conv.kernel_size[0]
            conv.weight.zero_()
            if kind == "uniform":
                conv.weight[:, 0, :] = 1.0 / k
            elif kind == "triangular":
                w = torch.tensor([1.0, 2.0, 1.0])[:k]
                conv.weight[:, 0, :] = w / w.sum()
            elif kind == "prev":
                conv.weight[:, 0, -2] = 1.0
            else:
                raise ValueError(f"unknown fixed kernel {kind!r}")
        model.conv_stem.scale.fill_(1.0)
