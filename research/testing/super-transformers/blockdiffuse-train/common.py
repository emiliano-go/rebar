"""Shared plumbing for the trained BlockDiffuse test.

The arm is the shipped Rebar 3.08M byte model plus one new embedding row used
as the absorbing MASK symbol.  Training and evaluation both run the real
Rebar6 forward on CPU; inside the block every exact/window attention layer is
made bidirectional by overriding each block's _attn_mask, the same hook the
untrained prototype used.  The slow path (GDN2) stays causal: that is a
property of the architecture, not of this script.
"""
import contextlib
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(HERE))))
ROOT = WORKTREE
MODEL_DIR = os.path.join(WORKTREE, "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
if WORKTREE not in sys.path:
    sys.path.insert(0, WORKTREE)

ARM = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
CORPUS = "/data/ornith-byte/corpus"
MASK_ID = 260          # row appended to the 260-symbol vocabulary
VOCAB = 261


# ------------------------------------------------------------------ model ---
def load_arm(ckpt=None):
    from loader import load_arm as _load
    model, ck = _load(ckpt or ARM)
    return model, ck


def add_mask_row(model, init="mean"):
    """Append one embedding row and return it as a trainable parameter."""
    old = model.emb
    new = torch.nn.Embedding(old.num_embeddings + 1, old.embedding_dim)
    with torch.no_grad():
        new.weight[:old.num_embeddings] = old.weight
        if init == "mean":
            new.weight[old.num_embeddings] = old.weight.mean(0)
        else:
            new.weight[old.num_embeddings] = 0.0
    model.emb = new
    return new.weight


def load_trained(path, arm=None):
    """Load a checkpoint written by train_blockdiff.py."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("arch") == "proxy":
        model = build_proxy(ck.get("d", 64), ck.get("layers", 4),
                            ck.get("heads", 4), ck.get("max_len", 128))
        add_mask_row(model, init="zero")
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
        model.requires_grad_(False)
        return model, ck
    model, _ = load_arm(arm)
    add_mask_row(model, init="zero")
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return model, ck


# ----------------------------------------------------------------- proxy ---
class ProxyBlock(torch.nn.Module):
    """Pre-norm bidirectional transformer block, same shape of computation as
    the arm's exact-attention layers but without window, slow path or MoE."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.n1 = torch.nn.RMSNorm(d)
        self.qkv = torch.nn.Linear(d, 3 * d, bias=False)
        self.out = torch.nn.Linear(d, d, bias=False)
        self.n2 = torch.nn.RMSNorm(d)
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(d, 4 * d, bias=False), torch.nn.SiLU(),
            torch.nn.Linear(4 * d, d, bias=False))

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.hd).transpose(1, 2)
        k = k.view(B, T, self.h, self.hd).transpose(1, 2)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, -1))
        return x + self.mlp(self.n2(x))


class ProxyByteLM(torch.nn.Module):
    """Interface-compatible with the arm: .emb, .blocks (empty), forward
    returns (logits, None).  Row j is next-byte, so the shifted block layout
    and every refinement/evaluation routine are shared with Rebar."""

    def __init__(self, d=64, layers=4, heads=4, max_len=128):
        super().__init__()
        self.d, self.max_len = d, max_len
        self.emb = torch.nn.Embedding(260, d)
        self.pos = torch.nn.Embedding(max_len, d)
        self.layers = torch.nn.ModuleList(
            [ProxyBlock(d, heads) for _ in range(layers)])
        self.norm = torch.nn.RMSNorm(d)
        self.blocks = []          # interface: no per-block mask override
        torch.nn.init.normal_(self.emb.weight, std=0.02)
        torch.nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids):
        B, T = ids.shape
        if T > self.max_len:
            raise ValueError("sequence %d > max_len %d" % (T, self.max_len))
        x = self.emb(ids) + self.pos(torch.arange(T))[None]
        for layer in self.layers:
            x = layer(x)
        return self.norm(x) @ self.emb.weight.T, None


def build_proxy(d=64, layers=4, heads=4, max_len=128):
    return ProxyByteLM(d=d, layers=layers, heads=heads, max_len=max_len)


@contextlib.contextmanager
def bidi_attention(model):
    """Make the in-tile attention of every block fully visible.

    Fresh sequence, no carry: K = sinks + T.  Every row may see every sink and
    every in-tile position.  Restores the original builders on exit.
    """
    saved = []
    for blk in model.blocks:
        saved.append(blk._attn_mask)

        def _all(T, K, dev, _blk=blk):
            return torch.ones(1, 1, T, K, dtype=torch.bool, device=dev)

        blk._attn_mask = _all
    try:
        yield model
    finally:
        for blk, fn in zip(model.blocks, saved):
            blk._attn_mask = fn


@contextlib.contextmanager
def causal_attention(model):
    """Ordinary next-byte visibility, with any override removed."""
    saved = [blk._attn_mask for blk in model.blocks]
    try:
        yield model
    finally:
        for blk, fn in zip(model.blocks, saved):
            blk._attn_mask = fn


def forward(model, ids, bidi=True):
    with (bidi_attention(model) if bidi else causal_attention(model)):
        logits, _ = model(ids)
    return logits


# ------------------------------------------------------------------- data ---
def load_bytes(split="train"):
    path = os.path.join(CORPUS, "%s.bin" % split)
    return np.memmap(path, dtype=np.uint8, mode="r")


def sample_windows(data, n, prefix, block, rng, extra=0):
    """(n, prefix+block) byte windows, plus `extra` following bytes."""
    L = prefix + block + extra
    hi = len(data) - L - 1
    if hi <= 0:
        raise ValueError("corpus shorter than one window")
    starts = rng.integers(0, hi, size=n)
    out = np.stack([np.asarray(data[s:s + L], dtype=np.int64)
                    for s in starts])
    return torch.from_numpy(out)


def mask_inputs(windows, prefix, block, rng, p=None, all_mask=False):
    """Replace block slots by MASK and return (ids, targets, masked, mask_p).

    ids      (n, prefix+block): prefix bytes + block slots
    targets  (n, block):       the true byte each row prefix-1+j predicts
    masked   (n, block):       which targets were hidden at their own slot
    """
    n = windows.shape[0]
    ids = windows[:, :prefix + block].clone()
    targets = windows[:, prefix:prefix + block].clone()
    if all_mask:
        masked = torch.ones(n, block, dtype=torch.bool)
        ps = torch.ones(n)
    else:
        if p is None:
            # half the examples are fully masked, the rest uniform in [.05, .95]
            u = torch.from_numpy(rng.random(n).astype(np.float32))
            full = u < 0.5
            ps = torch.from_numpy(
                rng.random(n).astype(np.float32)) * 0.9 + 0.05
            ps = torch.where(full, torch.ones_like(ps), ps)
        else:
            ps = torch.full((n,), float(p))
        masked = torch.from_numpy(
            rng.random((n, block)) < ps.numpy()[:, None])
        # a row with nothing masked would contribute no loss
        empty = ~masked.any(1)
        if empty.any():
            first = torch.from_numpy(
                rng.integers(0, block, size=int(empty.sum())))
            masked[empty.nonzero()[:, 0], first] = True
    ids[:, prefix:] = torch.where(masked, torch.full_like(ids[:, prefix:],
                                                         MASK_ID),
                                  ids[:, prefix:])
    return ids, targets, masked, ps


def diffusion_loss(logits, targets, masked, prefix, vocab=None):
    """CE of each target at its own predicting row (prefix-1+j)."""
    rows = logits[:, prefix - 1:prefix - 1 + targets.shape[1]]
    if vocab is not None:
        rows = rows[..., :vocab]
    ce = F.cross_entropy(rows.reshape(-1, rows.shape[-1]),
                        targets.reshape(-1), reduction="none")
    ce = ce.view(targets.shape)
    return (ce * masked).sum() / masked.sum().clamp(min=1), ce


# ------------------------------------------------------------------- misc ---
def set_threads(n=4):
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1) if torch.get_num_interop_threads() != 1 \
        else None


def save_json(path, obj):
    import json
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    return path


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]
