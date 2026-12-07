"""Multi-token prediction: train bytes n+2..n+4 from the hidden state at n.

The trunk keeps its ordinary next-byte loss. A final-norm hook supplies the
hidden state, and three recurrent bottleneck depths share the trunk embedding
and output head. No inference looping is involved.
"""
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

NAME = "mtp"
INFER_PASSES = 1
K = 3


class _Depth(nn.Module):
    def __init__(self, d, bottleneck):
        super().__init__()
        self.fuse = nn.Linear(2 * d, bottleneck)
        self.up = nn.Linear(bottleneck, d)

    def forward(self, previous, token_embedding):
        merged = torch.cat((previous, token_embedding), dim=-1)
        return self.up(F.gelu(self.fuse(merged)))


class _SharedBlock(nn.Module):
    def __init__(self, d, bottleneck):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(self.norm(x))))


class MTPHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        bottleneck = max(16, 5 * d // 8)
        self.depth_emb = nn.Parameter(torch.empty(K, d))
        self.depths = nn.ModuleList([_Depth(d, bottleneck) for _ in range(K)])
        self.block = _SharedBlock(d, bottleneck)
        nn.init.normal_(self.depth_emb, std=0.02)

    def forward(self, hidden, ids):
        if hidden.ndim != 3 or hidden.shape[:2] != ids.shape:
            raise ValueError("MTP hidden must have shape [B, seq, d] matching ids")
        if ids.shape[1] - (K + 1) <= 0:
            raise ValueError("MTP needs at least 5 positions to truncate n+4 targets")
        previous = hidden
        losses = []
        for i, depth in enumerate(self.depths):
            k = i + 1
            valid_k = ids.shape[1] - k - 1
            token = self.embedding(ids[:, k:k + valid_k]) + self.depth_emb[i]
            previous = depth(previous[:, :valid_k], token)
            previous = self.block(previous)
            logits = F.linear(previous, self.embedding.weight)
            target = ids[:, k + 1:k + 1 + valid_k].reshape(-1)
            losses.append(F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                          target))
        return losses

    @property
    def embedding(self):
        # Set by build(); a property avoids registering the trunk embedding a
        # second time under this module.
        return self._embedding

    def bind_embedding(self, embedding):
        # Bypass nn.Module.__setattr__: this is a trunk alias, not a new module.
        object.__setattr__(self, "_embedding", embedding)


def build(model) -> int:
    if hasattr(model, "mtp"):
        raise RuntimeError("MTP arm build() called twice on one model")
    head = MTPHead(model.d).to(device=model.emb.weight.device,
                               dtype=model.emb.weight.dtype)
    head.bind_embedding(model.emb)
    model.add_module("mtp", head)
    model._mtp_hidden = None

    def capture(_module, _inputs, output):
        if not torch.is_tensor(output):
            raise RuntimeError("MTP final-norm hook captured a non-tensor")
        model._mtp_hidden = output

    handle = model.norm.register_forward_hook(capture)
    model._mtp_hook = handle
    was_training = model.training
    model.eval()
    captured = []
    try:
        with torch.no_grad():
            probe_len = min(model.tile, 64)
            for value in (0, 1):
                probe = torch.full((2, probe_len), value, dtype=torch.long,
                                   device=model.emb.weight.device)
                model._mtp_hidden = None
                model(probe, ids_cpu=probe.cpu(), persistent_index=None)
                hidden = model._mtp_hidden
                if hidden is None or tuple(hidden.shape) != (2, probe_len, model.d):
                    raise RuntimeError("MTP hook did not capture [B, seq, d] final hidden")
                captured.append(hidden.detach().clone())
    finally:
        model.train(was_training)
    if torch.equal(captured[0], captured[1]):
        raise RuntimeError("MTP hook output did not change between two probe batches")
    model._mtp_hidden = captured[-1]
    return sum(p.numel() for p in head.parameters())


def step(model, ids, opt, ctx) -> dict:
    opt.zero_grad(set_to_none=True)
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if ids.device.type == "cuda" else nullcontext())
    model._mtp_hidden = None
    with autocast:
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=ctx["pidx"])
        logits = out[0] if isinstance(out, tuple) else out
        hidden = model._mtp_hidden
        if hidden is None or tuple(hidden.shape) != (*ids.shape, model.d):
            raise RuntimeError("MTP hook did not capture the training forward")
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, ctx["vocab"]).float(),
                             ids[:, 1:].reshape(-1))
        depth_ce = model.mtp(hidden, ids)
        mtp_ce = sum((0.3 / (i + 1)) * value
                     for i, value in enumerate(depth_ce)) / K
        loss = ce + mtp_ce
    if not torch.isfinite(loss):
        raise FloatingPointError("MTP produced a non-finite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    rec = {"ce": float(ce.detach()), "mtp_ce": float(mtp_ce.detach()),
           "loss": float(loss.detach())}
    rec.update({f"ce_mtp_{i + 1}": float(value.detach())
                for i, value in enumerate(depth_ce)})
    return rec
