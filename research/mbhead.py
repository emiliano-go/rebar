"""Multi-byte head: one forward call emits K bytes for one stream, not one.

Why this exists. A decode call costs a fixed ~6.5 ms on the device whether it
carries 1 byte or 256 (report §113, `call_cost`), so bytes per second on ONE
stream is calls per second times bytes per call. Batching raises total output
and leaves per-stream latency where it was. The only lever left for a single
conversation is fewer calls for the same bytes, which means the model must say
several bytes at once.

Design, deliberately the smallest one that answers the question. The trunk keeps
its ordinary next-byte head and its ordinary loss. Offsets 2..K get a learned
depth vector added to the final normed hidden state and are read through the
SAME tied output projection:

    logits_o = (norm(h_t) + depth[o - 1]) @ emb.weight.T       o = 1..K

Offset 1 is exactly the trunk head, so a K-head checkpoint served with K=1 is
the old model byte for byte and the two serving modes are one ablation on one
set of weights. The head adds (K-1) * d parameters (768 at K=4, d=256) and
shares the byte geometry the output head already has; an independent Linear per
offset would add K * 260 * d and measures something else, since it would no
longer ask whether the existing output space can carry the extra bytes.

The limit, stated up front: byte t+o is predicted without seeing bytes
t+1..t+o-1. That is what "several bytes per call" means here and it is why the
decode is measured for exactness instead of assumed exact.

The normed hidden is read with a forward hook on `model.norm`, the same way
`arm_mtp.py` captures it, because `forward` returns logits and not the hidden
state it built them from.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Weight of offset o's auxiliary loss: DECAY ** (o - 1). The trunk's own
# next-byte loss carries weight 1 and each extra offset carries a fraction of the
# one before it. The value is a choice, not a measurement, so it is a parameter
# and not a constant: a head that costs the trunk accuracy at 0.5 has to be
# retried at a smaller weight before anyone can say whether predicting ahead is
# impossible here or merely priced too high.
DECAY = 0.5


class MultiByteHead(nn.Module):
    """Depth vectors for offsets 2..K over a tied output projection."""

    def __init__(self, d: int, k: int, decay: float = DECAY):
        super().__init__()
        if k < 2:
            raise ValueError("a multi-byte head needs k >= 2 offsets")
        self.k = int(k)
        self.d = int(d)
        self.decay = float(decay)
        # zeros, so an untrained head is the trunk head K-1 times over and a
        # fresh arm does not start by predicting noise at the extra offsets
        self.depth = nn.Parameter(torch.zeros(self.k - 1, self.d))

    def logits(self, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """(B, d) post-norm hidden -> (k, B, vocab), offset 1 first."""
        if hidden.ndim != 2 or hidden.shape[1] != self.d:
            raise ValueError(f"expected (B, {self.d}) hidden, got {tuple(hidden.shape)}")
        out = [F.linear(hidden, weight)]
        for j in range(self.k - 1):
            out.append(F.linear(hidden + self.depth[j], weight))
        return torch.stack(out, 0)

    def loss(self, hidden: torch.Tensor, weight: torch.Tensor,
             ids: torch.Tensor, mask: torch.Tensor) -> tuple:
        """Auxiliary CE for offsets 2..K, on the supervised span only.

        `mask[p]` means "position p predicts ids[p+1]". Offset o is predicted at
        position p for byte p+o, so its label is supervised exactly where
        mask[p+o-1] is set -- slicing the mask by o-1 keeps the auxiliary loss on
        the answer and off the prompt and the padding, which is the same regime
        the trunk trains under.
        """
        B, T = ids.shape
        vocab = weight.shape[0]
        total = hidden.new_zeros(())
        per_offset = []
        for o in range(2, self.k + 1):
            n = T - o
            if n <= 0:
                per_offset.append(None)
                continue
            lg = F.linear(hidden[:, :n] + self.depth[o - 2], weight).float()
            tgt = ids[:, o:o + n]
            sel = mask[:, o - 1:o - 1 + n]
            ce = F.cross_entropy(lg.reshape(-1, vocab), tgt.reshape(-1),
                                 reduction="none")
            ce = ce[sel.reshape(-1)]
            if ce.numel() == 0:
                per_offset.append(None)
                continue
            value = ce.mean()
            total = total + (self.decay ** (o - 1)) * value
            per_offset.append(round(float(value.detach()), 4))
        return total, per_offset


def build(model, k: int, decay: float = DECAY) -> int:
    """Attach a head to `model` and start capturing its normed hidden.

    Returns the parameter count added, so the arm's log says how much it paid.
    """
    if k < 2:
        return 0
    if hasattr(model, "mb"):
        raise RuntimeError("multi-byte head already attached")
    head = MultiByteHead(model.d, k, decay).to(device=model.emb.weight.device,
                                              dtype=model.emb.weight.dtype)
    model.add_module("mb", head)
    model._mb_hidden = None

    def capture(_module, _inputs, output):
        if not torch.is_tensor(output):
            raise RuntimeError("the norm hook captured a non-tensor")
        model._mb_hidden = output

    model._mb_hook = model.norm.register_forward_hook(capture)
    return sum(p.numel() for p in head.parameters())


def hidden(model):
    """The hidden the last forward built its logits from, or a clear failure."""
    h = getattr(model, "_mb_hidden", None)
    if h is None:
        raise RuntimeError("no hidden captured: the multi-byte head is not attached")
    return h
