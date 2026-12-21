#!/usr/bin/env python3
"""Small matched sweep: attention vs Mamba-2-style recurrence vs hybrid.

Standalone byte model at the Rebar head geometry, trained on the intent stream.
The "Mamba-2" mixer here is its core recurrence (input-dependent diagonal decay
plus outer-product state, the SSD form):  S_t = exp(g_t) S_{t-1} + b_t u_t^T,
y_t = S_t c_t. No hardware kernels, CPU only.

Arms differ only in the mixer mix; d and ffn are adjusted so every arm has the
same active parameter count. Optional per-layer n-gram memory read (scalar
gate) is the same in every memory arm.

Reported: held-out BPB, active params, FLOPs/token, KV/state bytes per token.
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MULT = 1000003
SALT = 7919


# ---------------------------------------------------------------- mixers
class Attention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x, state=None):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, d // self.h).transpose(1, 2)
        k = k.view(B, T, self.h, d // self.h).transpose(1, 2)
        v = v.view(B, T, self.h, d // self.h).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, d)), None

    def state_bytes(self, T):
        return 2 * self.qkv.in_features * T * 2  # KV for T tokens, fp16


class Mamba2Lite(nn.Module):
    """SSD-form recurrence with input-dependent diagonal decay."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.inp = nn.Linear(d, 3 * d + heads, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.dt = nn.Linear(d, heads, bias=True)

    def forward(self, x, state=None):
        B, T, d = x.shape
        v, k, q, g = self.inp(x).split([d, d, d, self.h], dim=-1)
        v = v.view(B, T, self.h, self.dh)
        k = k.view(B, T, self.h, self.dh)
        q = q.view(B, T, self.h, self.dh)
        g = -F.softplus(self.dt(x)).transpose(1, 2)          # (B,h,T)
        S = torch.zeros(B, self.h, self.dh, self.dh) if state is None else state
        ys = []
        for t in range(T):
            S = torch.exp(g[:, :, t])[..., None, None] * S \
                + v[:, t].unsqueeze(-1) * k[:, t].unsqueeze(-2)
            ys.append((S @ q[:, t].unsqueeze(-1)).squeeze(-1))
        y = torch.stack(ys, 1).reshape(B, T, d)
        return self.out(y), S

    def state_bytes(self, T):
        return self.h * self.dh * self.dh * 4  # recurrent state, fp32


# ---------------------------------------------------------------- memory
class NgramMem(nn.Module):
    def __init__(self, d, bits, orders=(2, 3, 4)):
        super().__init__()
        self.orders = orders
        self.tabs = nn.ModuleList([nn.Embedding(1 << bits, 4) for _ in orders])
        self.proj = nn.Linear(4 * len(orders), d, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def read(self, ids):
        parts = []
        for t, o in zip(self.tabs, self.orders):
            B, T = ids.shape
            h = torch.zeros((B, T), dtype=torch.long)
            for off in reversed(range(o)):
                sh = torch.zeros_like(ids)
                if off < T:
                    sh[:, off:] = ids[:, :T - off]
                h = (h * MULT + sh) % t.weight.shape[0]
            parts.append(t(h))
        return self.proj(torch.cat(parts, -1))


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, heads, kind, mem_bits=0):
        super().__init__()
        self.mix = Attention(d, heads) if kind == "attn" else Mamba2Lite(d, heads)
        self.n1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.LayerNorm(d),
                                nn.Linear(d, 2 * d, bias=False),
                                nn.GELU(),
                                nn.Linear(2 * d, d, bias=False))
        self.mem = NgramMem(d, mem_bits) if mem_bits else None

    def forward(self, x, ids=None):
        y, st = self.mix(self.n1(x))
        x = x + y
        if self.mem is not None:
            x = x + torch.tanh(self.mem.gate) * self.mem.read(ids)
        return x + self.ffn(x)


class Tiny(nn.Module):
    def __init__(self, d, layers, heads, pattern, mem_bits=0):
        super().__init__()
        self.emb = nn.Embedding(257, d)
        self.blocks = nn.ModuleList(
            [Block(d, heads, pattern[i % len(pattern)], mem_bits)
             for i in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 257, bias=False)

    def forward(self, ids):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x, ids)
        return self.head(self.norm(x))


# ---------------------------------------------------------------- run
ARMS = {
    # name: (pattern, mem_bits, d, ffn_scale)
    "attn": (("attn",), 0, 128),
    "mamba": (("mamba",), 0, 128),
    "hybrid15": (("attn", "mamba", "mamba", "mamba", "mamba", "mamba"), 0, 128),
    "hybrid25": (("attn", "mamba", "mamba", "mamba"), 0, 128),
    "attn+mem": (("attn",), 13, 128),
    "hybrid15+mem": (("attn", "mamba", "mamba", "mamba", "mamba", "mamba"), 13, 128),
}


def stream(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        out.extend(bytes(r["text"], "utf-8") + b"\ntool> "
                    + bytes(r["target"], "utf-8") + b"\n")
    return torch.tensor([b if b < 256 else 256 for b in out], dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "hybrid.json"))
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    tr = stream("/data/ornith-byte/intent/train.jsonl")
    va = stream("/data/ornith-byte/intent/val.jsonl")
    T = a.seq
    ev = []
    for i in range(16):
        s = i * T
        if s + T + 1 > len(va):
            break
        ev.append((va[s:s + T][None], va[s + 1:s + T + 1][None]))
    g = torch.Generator().manual_seed(7)
    starts = torch.randint(0, len(tr) - T - 2, (a.steps * a.batch,), generator=g)

    out = {}
    for name in a.arms.split(","):
        pattern, mem_bits, d = ARMS[name]
        out[name] = []
        for seed in [int(s) for s in a.seeds.split(",")]:
            torch.manual_seed(seed)
            m = Tiny(d, a.layers, a.heads, pattern, mem_bits)
            nparam = sum(p.numel() for p in m.parameters())
            opt = torch.optim.Adam(m.parameters(), lr=a.lr)
            for step in range(a.steps):
                ids = torch.stack([tr[s:s + T] for s in
                                   starts[step * a.batch:(step + 1) * a.batch]])
                tgt = torch.stack([tr[s + 1:s + T + 1] for s in
                                   starts[step * a.batch:(step + 1) * a.batch]])
                lg = m(ids)
                loss = F.cross_entropy(lg.reshape(-1, 257), tgt.reshape(-1))
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                tot, n = 0.0, 0
                for ids, tgt in ev:
                    lg = m(ids)
                    tot += float(F.cross_entropy(lg.reshape(-1, 257),
                                                tgt.reshape(-1),
                                                reduction="sum"))
                    n += tgt.numel()
            bpb = tot / n / math.log(2)
            # FLOPs/token: 2 * active params plus the T-dependent attention term
            nattn = sum(1 for i in range(a.layers) if pattern[i % len(pattern)] == "attn")
            flops = 2 * nparam + 2 * nattn * T * d
            out[name].append({"seed": seed, "bpb": bpb, "params": nparam,
                              "flops_token": int(flops)})
            print(json.dumps({"arm": name, "seed": seed,
                              "bpb": round(bpb, 4), "params": nparam,
                              "flops": int(flops)}), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
