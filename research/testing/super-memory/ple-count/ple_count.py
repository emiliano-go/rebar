#!/usr/bin/env python3
"""COUNT-style host n-gram tables + per-layer channel gates (N-gram PLE shape).

Runnable 10-20M byte-level prototype on CPU.  See PRE-REGISTRATION.md.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MULT = 1000003
SALT = 7919
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = "/data/ornith-byte/corpus/train.txt"
VAL = "/data/ornith-byte/corpus/val.txt"


def hash_ids(ids, order, buckets):
    """The repo's engram fold (model/engram.py): oldest byte first, salt per order."""
    h = torch.zeros_like(ids)
    for off in range(order - 1, -1, -1):
        shifted = torch.zeros_like(ids)
        if off:
            shifted[:, off:] = ids[:, :-off]
        else:
            shifted = ids
        h = h * MULT + shifted
    return (h + order * SALT) % buckets


class CountMemory(nn.Module):
    """Fixed n-gram tables filled from corpus counts; rows are never trained."""

    def __init__(self, orders, dim, buckets):
        super().__init__()
        self.orders = tuple(orders)
        self.dim = dim
        self.buckets = buckets
        table = torch.zeros(len(orders), buckets, dim)
        for oi, order in enumerate(self.orders):
            g = torch.Generator().manual_seed(1234 + order)
            v = torch.randn(buckets, dim, generator=g)
            table[oi] = v / v.norm(dim=1, keepdim=True).clamp(min=1e-6)
        self.register_buffer("table", table)

    @torch.no_grad()
    def fill(self, data, limit=2_000_000):
        ids = torch.from_numpy(np.asarray(data[:limit], dtype=np.int64)).unsqueeze(0)
        for oi, order in enumerate(self.orders):
            h = hash_ids(ids, order, self.buckets)[0]
            counts = torch.bincount(h, minlength=self.buckets).float()
            scale = torch.log1p(counts)
            scale = scale / scale.max().clamp(min=1.0)
            self.table[oi] = self.table[oi] * scale.unsqueeze(1)

    def bytes_(self):
        return self.table.numel() * self.table.element_size()


class PLELayer(nn.Module):
    """Per-layer gated read of the fixed n-gram tables (scalar or channel gate)."""

    def __init__(self, d, mem, gate="channel"):
        super().__init__()
        self.mem = mem
        self.gate_mode = gate
        e = mem.dim * len(mem.orders)
        self.gate = nn.Linear(d, 1 if gate == "scalar" else e)
        self.proj = nn.Linear(e, d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, ids):
        vals = [self.mem.table[oi][hash_ids(ids, order, self.mem.buckets)]
                for oi, order in enumerate(self.mem.orders)]
        v = torch.cat(vals, dim=-1)
        g = torch.sigmoid(self.gate(x))
        return x + self.proj(g * v)


class Block(nn.Module):
    def __init__(self, d, heads, ffn, ple=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))
        self.ple = ple

    def forward(self, x, ids):
        h = self.ln1(x)
        t = x.shape[1]
        mask = torch.triu(torch.full((t, t), float('-inf'), device=x.device), diagonal=1)
        a, _ = self.attn(h, h, h, need_weights=False, attn_mask=mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        if self.ple is not None:
            x = self.ple(x, ids)
        return x


class ByteLM(nn.Module):
    def __init__(self, d=384, layers=6, heads=4, ffn=1536, ctx=192, use_ple=False,
                 orders=(2, 3, 4), ple_dim=8, buckets=1 << 17, gate="channel"):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(256, d)
        self.pos = nn.Embedding(ctx + 1, d)
        self.mems = []
        blocks = []
        for _ in range(layers):
            ple = None
            if use_ple:
                mem = CountMemory(orders, ple_dim, buckets)
                self.mems.append(mem)
                ple = PLELayer(d, mem, gate=gate)
            blocks.append(Block(d, heads, ffn, ple))
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
        for b in self.blocks:
            x = b(x, ids)
        return self.head(self.ln_f(x))

    def active_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def table_bytes(self):
        return sum(m.bytes_() for m in self.mems)


def get_data():
    train = np.frombuffer(open(TRAIN, "rb").read(), dtype=np.uint8)
    val = np.frombuffer(open(VAL, "rb").read(), dtype=np.uint8)
    return train, val


def batch(data, gen, bs, ctx):
    starts = torch.randint(0, len(data) - ctx - 1, (bs,), generator=gen)
    return torch.stack([torch.from_numpy(data[int(s):int(s) + ctx + 1].astype(np.int64))
                        for s in starts])


def val_batches(val, bs=16, ctx=192, n=4, seed=99):
    g = torch.Generator().manual_seed(seed)
    return [batch(val, g, bs, ctx) for _ in range(n)]


@torch.no_grad()
def eval_bpc(model, batches):
    model.eval()
    tot, toks = 0.0, 0
    for ids in batches:
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 256),
                              ids[:, 1:].reshape(-1), reduction="sum")
        tot += float(loss)
        toks += ids[:, 1:].numel()
    model.train()
    return tot / toks / math.log(2)


def train(model, data, steps, bs, ctx, seed, lr=3e-4):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 20) *
        (0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    t0 = time.time()
    losses = []
    for step in range(steps):
        ids = batch(data, g, bs, ctx)
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 256),
                              ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 100 == 0:
            print("  step %d loss %.4f  %.1fs" % (step + 1, np.mean(losses[-100:]),
                                                 time.time() - t0), flush=True)
    return losses, time.time() - t0


# ---------------------------------------------------------------- copy probe
def copy_candidates(seq, max_n=8):
    last = {}
    cand = [None] * len(seq)
    for t in range(1, len(seq)):
        for n in range(min(max_n, t), 0, -1):
            k = bytes(seq[t - n:t])
            if k in last:
                cand[t] = seq[last[k]]
                break
        for n in range(1, min(max_n, t) + 1):
            last[bytes(seq[t - n:t])] = t
    return cand


@torch.no_grad()
def probe(model, val, trials=100, dists=(32, 96, 144), beta=8.0, seed=7):
    rng = np.random.default_rng(seed)
    out = {}
    for D in dists:
        nll, nll_copy, exact, exact_copy = [], [], 0, 0
        for _ in range(trials):
            fact = rng.integers(0, 256, 8).astype(np.uint8)
            pre = val[rng.integers(0, len(val) - 8):][:8]
            filler = val[rng.integers(0, len(val) - D):][:D]
            mark = np.frombuffer(b" fact: ", dtype=np.uint8)
            seq = np.concatenate([pre, mark, fact, filler, mark, fact])
            ids = torch.from_numpy(seq.astype(np.int64))[None]
            logits = model(ids)[0]
            start = len(seq) - 8
            lp = F.log_softmax(logits[start - 1:-1], dim=-1)
            base = -float(sum(lp[i, int(seq[start + i])] for i in range(8))) / 8
            cand = copy_candidates([int(x) for x in seq])
            biased = logits.clone()
            for t in range(start, len(seq)):
                if cand[t] is not None:
                    biased[t - 1, cand[t]] += beta
            lp2 = F.log_softmax(biased[start - 1:-1], dim=-1)
            cp = -float(sum(lp2[i, int(seq[start + i])] for i in range(8))) / 8
            pred = biased[start:start + 8].argmax(-1)
            pred2 = logits[start:start + 8].argmax(-1)
            exact += int(bool((pred == torch.from_numpy(seq[start:start + 8].astype(np.int64))).all()))
            exact_copy += int(bool((pred2 == torch.from_numpy(seq[start:start + 8].astype(np.int64))).all()))
            nll.append(base)
            nll_copy.append(cp)
        out[D] = {"nll": float(np.mean(nll)), "nll_copy": float(np.mean(nll_copy)),
                  "exact": exact / trials, "exact_no_copy": exact_copy / trials}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=192)
    ap.add_argument("--dense-steps", type=int, default=0,
                    help="extra dense run at 2x steps (compute gate)")
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1536)
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    train_data, val_data = get_data()
    batches = val_batches(val_data)
    res = {"torch": torch.__version__, "steps": args.steps, "bs": args.bs, "d": args.d, "layers": args.layers,
           "ctx": args.ctx, "train_bytes": int(len(train_data)),
           "val_bytes": int(len(val_data)), "models": {}}

    # PLE model first, then match the dense active parameter count.
    ple = ByteLM(d=args.d, layers=args.layers, heads=args.heads, ffn=args.ffn, ctx=args.ctx, use_ple=True)
    for m in ple.mems:
        m.fill(train_data)
    ple_params = ple.active_params()
    dense = ByteLM(d=args.d, layers=args.layers, heads=args.heads, ffn=args.ffn, ctx=args.ctx, use_ple=False)
    extra = ple_params - dense.active_params()
    per_width = args.layers * 2 * args.d
    dense_ffn = args.ffn + round(extra / per_width)
    dense = ByteLM(d=args.d, layers=args.layers, heads=args.heads, ffn=dense_ffn, ctx=args.ctx, use_ple=False)
    res["params"] = {"ple_active": ple_params,
                     "dense_active": dense.active_params(),
                     "dense_ffn": dense_ffn,
                     "table_bytes": ple.table_bytes()}
    print("params", res["params"], flush=True)

    for name, model, steps in (("dense", dense, args.steps),
                              ("ple", ple, args.steps)):
        print("training", name, flush=True)
        losses, wall = train(model, train_data, steps, args.bs, args.ctx, seed=0)
        bpc = eval_bpc(model, batches)
        res["models"][name] = {"bpc": bpc, "wall_s": wall,
                              "final_train_loss": float(np.mean(losses[-50:])),
                              "curve": [float(np.mean(losses[i:i + 50]))
                                        for i in range(0, len(losses), 50)]}
        print(name, "bpc", bpc, "wall", wall, flush=True)

    if args.dense_steps:
        print("training dense-2x", flush=True)
        dense2 = ByteLM(d=args.d, layers=args.layers, heads=args.heads, ffn=dense_ffn, ctx=args.ctx, use_ple=False)
        _, wall = train(dense2, train_data, args.dense_steps, args.bs, args.ctx, seed=0)
        res["models"]["dense_2x"] = {"bpc": eval_bpc(dense2, batches), "wall_s": wall}

    # latency: full forward of each model, same batch
    ids = batches[0][:, :args.ctx]
    timings = {}
    for name, model in (("dense", dense), ("ple", ple)):
        model.eval()
        with torch.no_grad():
            for _ in range(3):
                model(ids)
            t0 = time.time()
            for _ in range(10):
                model(ids)
            timings[name] = (time.time() - t0) / 10
    res["forward_s"] = timings
    res["ple_overhead_frac"] = (timings["ple"] - timings["dense"]) / timings["dense"]

    print("probe dense", flush=True)
    res["probe_dense"] = probe(dense, val_data)
    print("probe ple", flush=True)
    res["probe_ple"] = probe(ple, val_data)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "models"}, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
