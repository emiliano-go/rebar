"""Block with a configurable local attention window, for the review's fast-clock sweep.

The review's point: a 128-byte window is roughly 20-30 English words, which is small for a byte-level
model, and paragraph-level consistency then rests entirely on the slow clock. It asked for 128 / 512 /
2048 / full to be compared. This makes the window a parameter so that comparison is one number.
"""
import torch
import torch.nn as nn
from arch_rope import rope_tables, apply_rope, HEADS

class Block(nn.Module):
    def __init__(self, d, window=None):
        super().__init__()
        self.window = window
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        Bs, Ts, d = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        q, k, v = (t.view(Bs, Ts, HEADS, d // HEADS).transpose(1, 2) for t in (q, k, v))
        cos, sin = rope_tables(Ts, d // HEADS, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if self.window is None or self.window >= Ts:
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            i = torch.arange(Ts, device=x.device)
            allowed = (i[:, None] >= i[None, :]) & ((i[:, None] - i[None, :]) < self.window)
            a = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.o(a.transpose(1, 2).reshape(Bs, Ts, d))
        return x + self.down(torch.nn.functional.gelu(self.up(self.n2(x))))

class Net(nn.Module):
    def __init__(self, vocab=260, d=128, k_blocks=2, passes=4, window=None):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, window) for _ in range(k_blocks)])
        self.passes = passes
        self.norm = nn.LayerNorm(d)

    def forward(self, ids, hidden=False):
        x = self.emb(ids)
        for _ in range(self.passes):
            for b in self.blocks:
                x = b(x)
        x = self.norm(x)
        return x if hidden else torch.nn.functional.linear(x, self.emb.weight)
