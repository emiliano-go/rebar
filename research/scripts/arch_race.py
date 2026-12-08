"""Architecture race: causal attention vs damped-resonator mixing, everything else equal.

Both models share the block shell, SwiGLU FFN, norms and head; the only
difference is the token-mixing module. Trained from scratch on the same byte
corpus for the same number of steps, then compared on held-out bits/byte.

The resonator implements the published kernel directly as a depthwise causal
convolution:

    k_h[t] = exp(-alpha_h * t) * cos(omega_h * t + phi_h)
    y_h    = (k_h * u_h)(t)            # convolution over the sequence
    out    = W_o(y)

which is exact at the sequence lengths we use and needs no FFT.
"""
import argparse
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from byte_agent.model import RMSNorm, SwiGLU
from v2 import OnFlyRoPE

CORPUS = "/data/ornith-byte/corpus"
KNORM = False


class AttnMixer(nn.Module):
    """Full causal multi-head attention with RoPE — the strong baseline."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rope = OnFlyRoPE(self.hd)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        mk = torch.arange(T, device=x.device)
        q = self.rope(q.view(B, T, self.h, self.hd).transpose(1, 2), mk)
        k = self.rope(k.view(B, T, self.h, self.hd).transpose(1, 2), mk)
        v = v.view(B, T, self.h, self.hd).transpose(1, 2)
        a = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x.device), diagonal=1)
        a = (a + mask).softmax(-1)
        y = (a @ v).transpose(1, 2).reshape(B, T, d)
        return self.out(y)


class ResonMixer(nn.Module):
    """Damped-oscillator mixing: per head a learned decay, frequency and phase.

    No attention, no KV cache: the same weights can run as a convolution while
    training and as a fixed-size complex recurrence while decoding.
    """

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.hd = heads, d // heads
        self.gate_p = nn.Linear(d, d, bias=False)
        self.v_p = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        # half-lives spread over 2 .. 2048 tokens, as published
        hl = torch.exp(torch.linspace(math.log(2.0), math.log(2048.0), heads))
        self.alpha = nn.Parameter(1.0 / hl)
        self.omega = nn.Parameter(torch.linspace(0.0, math.pi, heads).clone())
        self.phi = nn.Parameter(torch.zeros(heads))

    def kernel(self, T, device):
        t = torch.arange(T, device=device, dtype=torch.float32)
        a = self.alpha.float()[:, None]
        w = self.omega.float()[:, None]
        p = self.phi.float()[:, None]
        k = torch.exp(-a * t) * torch.cos(w * t + p)  # (H, T)
        if KNORM:
            k = k / k.sum(-1, keepdim=True).clamp(min=1e-6)
        return k

    def forward(self, x):
        B, T, d = x.shape
        u = self.v_p(x).view(B, T, self.h, self.hd).permute(0, 2, 3, 1)  # B,H,hd,T
        k = self.kernel(T, x.device)  # H,T
        ch = u.reshape(B, self.h * self.hd, T)
        w = k.repeat_interleave(self.hd, 0)[:, None, :].to(ch.dtype)  # H*hd,1,T
        y = F.conv1d(F.pad(ch, (T - 1, 0)), w, groups=self.h * self.hd)  # B, H*hd, T
        y = y.view(B, self.h, self.hd, T).permute(0, 3, 1, 2).reshape(B, T, d)
        y = y * torch.sigmoid(self.gate_p(x))  # content gate, matches attention's param cost
        return self.out(y)


class Block(nn.Module):
    def __init__(self, d, heads, hidden, kind):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.mix = AttnMixer(d, heads) if kind == "attn" else ResonMixer(d, heads)
        self.mlp = SwiGLU(type("C", (), {"d_model": d, "ffn_hidden": hidden})())

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        x = x + self.mlp(self.n2(x))
        return x


class Tiny(nn.Module):
    def __init__(self, d=128, layers=8, heads=4, kind="attn", vocab=256):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, heads, 4 * d, kind) for _ in range(layers)])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.nf(x))


def batches(path, seq, bs, steps, seed):
    data = torch.frombuffer(bytearray(open(path, "rb").read()), dtype=torch.uint8).long()
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        off = torch.randint(0, len(data) - seq - 1, (bs,), generator=g)
        idx = off[:, None] + torch.arange(seq)[None, :]
        yield data[idx], data[idx + 1]


@torch.no_grad()
def val_bpb(model, seq=128, nb=40, device="cuda"):
    model.eval()
    tot, n = 0.0, 0
    for x, y in batches(f"{CORPUS}/val.bin", seq, 32, nb, seed=999):
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        tot += float(loss) * y.numel()
        n += y.numel()
    model.train()
    return tot / n / math.log(2)


def run(kind, steps, seq, bs, d, layers, heads, lr, device, seed=0):
    torch.manual_seed(seed)
    model = Tiny(d, layers, heads, kind).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)

    def lr_at(s):
        if s < warm:
            return (s + 1) / warm
        p = (s - warm) / max(1, steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    t0 = time.time()
    model.train()
    for i, (x, y) in enumerate(batches(f"{CORPUS}/train.bin", seq, bs, steps, seed=seed)):
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (i + 1) % max(1, steps // 8) == 0:
            print(f"  {kind} step {i+1}/{steps} train {float(loss):.3f} bpb {float(loss)/math.log(2):.3f}", flush=True)
    dt = time.time() - t0
    short = val_bpb(model, seq=128, device=device)
    long_ = val_bpb(model, seq=512, device=device) if seq >= 128 else float("nan")
    print(
        f"RESULT {kind} params={n_par} steps={steps} seq={seq} bs={bs} "
        f"train_s={dt:.1f} val_bpb@128={short:.4f} val_bpb@512={long_:.4f}",
        flush=True,
    )
    return dict(kind=kind, params=n_par, bpb128=short, bpb512=long_)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--kinds", default="attn,reson")
    ap.add_argument("--tag", default="race")
    ap.add_argument("--knorm", type=int, default=0)
    a = ap.parse_args()
    globals()["KNORM"] = a.knorm

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    for kind in a.kinds.split(","):
        out.append(run(kind, a.steps, a.seq, a.bs, a.d, a.layers, a.heads, a.lr, dev))
    print("RACE-DONE", a.tag, out, flush=True)
