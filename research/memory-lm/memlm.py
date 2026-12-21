"""Rebar-Memory POC: host n-gram COUNT memory read through per-layer gates.

Active (learned) parameters stay in the transformer; the n-gram count tables
live in host memory and are never optimized. Each layer reads a count-derived
memory vector through a channel gate, and the tables can be swapped at
inference (Dynamic Engram) with no weight change.

COUNT (arXiv 2610.20456): n-gram counts weight the model's own token
embeddings, so the memory adds no learned table parameters.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(
    REPO, "research", "prototypes", "super-gap-model-learning", "experiments"))
from tiny import (ByteLM, VOCAB, eval_bpb, load_bytes, n_params,  # noqa: E402
                  set_seed)

CORPUS = "/data/ornith-byte/corpus"
RESULTS = os.path.join(HERE, "results")
ORDERS = (2, 3, 4, 5)
TOPK = 8


def pack_hist(ids, order):
    """(N,) int64: the last `order` bytes ending at each position, oldest low."""
    key = np.zeros(len(ids), dtype=np.int64)
    for j in range(order):
        key |= np.asarray(ids, dtype=np.int64) << (8 * j)
    return key


class CountStore:
    """Exact n-gram counts in host memory: sorted (history, next) occurrences."""

    def __init__(self, keys, nexts, orders=ORDERS):
        self.keys = keys          # list of int64 arrays, one per order
        self.nexts = nexts        # list of uint8 arrays
        self.orders = tuple(orders)

    @classmethod
    def from_bytes(cls, data, orders=ORDERS, max_positions=None):
        data = np.asarray(data, dtype=np.uint8)
        if max_positions:
            data = data[:max_positions]
        keys, nexts = [], []
        for o in orders:
            n = len(data) - o
            key = np.zeros(n, dtype=np.int64)
            for j in range(o):
                key |= data[o - 1 - j:o - 1 - j + n].astype(np.int64) << (8 * j)
            nxt = data[o:o + n]
            order = np.argsort(key, kind="stable")
            keys.append(np.ascontiguousarray(key[order]))
            nexts.append(np.ascontiguousarray(nxt[order]))
        return cls(keys, nexts, orders)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **{"k%d" % i: k for i, k in enumerate(self.keys)},
                 **{"n%d" % i: n for i, n in enumerate(self.nexts)},
                 orders=np.array(self.orders))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        o = len([k for k in z.files if k.startswith("k")])
        orders = tuple(int(x) for x in z["orders"]) if "orders" in z.files else ORDERS
        return cls([z["k%d" % i] for i in range(o)],
                   [z["n%d" % i] for i in range(o)], orders)

    def table_bytes(self):
        return sum(k.nbytes for k in self.keys) + sum(n.nbytes for n in self.nexts)

    def lookup(self, ids):
        """(positions, orders, TOPK) sparse read for one (T,) id sequence.

        Returns pos (long), byte (long), weight (float), order (long), each
        flattened; positions with no match are dropped.
        """
        ids = np.asarray(ids, dtype=np.int64)
        T = len(ids)
        P, B, W, O = [], [], [], []
        for oi, o in enumerate(self.orders):
            if T < o + 1:
                continue
            pos = np.arange(o - 1, T)          # predict ids[pos+1]
            q = np.zeros(len(pos), dtype=np.int64)
            for j in range(o):
                q |= ids[pos - j] << (8 * j)
            keys, nexts = self.keys[oi], self.nexts[oi]
            idx = np.searchsorted(keys, q, side="left")
            off = idx[:, None] + np.arange(TOPK)[None, :]
            off = np.minimum(off, max(0, len(keys) - 1))
            valid = (idx[:, None] < len(keys)) & (keys[off] == q[:, None])
            nb = nexts[off]
            w = valid.astype(np.float32)
            w /= np.maximum(w.sum(1, keepdims=True), 1.0)
            m = w > 0
            P.append(np.repeat(pos, TOPK)[m.ravel()])
            B.append(nb[m])
            W.append(w[m])
            O.append(np.full(m.sum(), oi, dtype=np.int64))
        if not P:
            return (torch.zeros(0, dtype=torch.long),) * 4
        return (torch.from_numpy(np.concatenate(P)),
                torch.from_numpy(np.concatenate(B).astype(np.int64)),
                torch.from_numpy(np.concatenate(W)),
                torch.from_numpy(np.concatenate(O)))


class MemReadScalar(nn.Module):
    """One layer's read with a single scalar gate (small-scale recommendation)."""

    def __init__(self, d, gate_init=-2.0):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, x, mem):
        return x + torch.sigmoid(self.gate) * self.proj(mem)


class MemRead(nn.Module):
    """One layer's read of the count memory: channel gate times a projection."""

    def __init__(self, d, gate_init=-2.0):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.gate = nn.Linear(d, d)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, float(gate_init))
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, x, mem):
        return x + torch.sigmoid(self.gate(x)) * self.proj(mem)


class MemByteLM(ByteLM):
    def __init__(self, d=128, layers=4, heads=4, ffn=512, orders=ORDERS,
                 mem_layers=-1, scalar_gate=0, gate_init=-2.0, **kw):
        super().__init__(d=d, layers=layers, heads=heads, ffn=ffn, **kw)
        self.orders = tuple(orders)
        self.order_w = nn.Parameter(torch.zeros(len(self.orders)))
        if isinstance(mem_layers, str):
            sel = (range(layers) if mem_layers.strip() in ("", "-1")
                   else [int(i) for i in mem_layers.split(",")])
        else:
            sel = range(layers) if int(mem_layers) < 0 else [int(mem_layers)]
        self.mem_at = set(sel)
        cls = MemReadScalar if int(scalar_gate) else MemRead
        self.mem = nn.ModuleDict({str(i): cls(d, gate_init) for i in self.mem_at})

    def mem_vec(self, entries, emb, n):
        pos, byte, w, order = entries
        D = emb.shape[1]
        out = torch.zeros(n, D)
        if len(pos) == 0:
            return out
        weights = torch.softmax(self.order_w, 0)
        vec = emb[byte] * (w * weights[order])[:, None]
        out.index_add_(0, pos, vec)
        return out

    def forward(self, ids, entries=None, targets=None, aux=None):
        x = self.emb(ids)
        B, T = ids.shape
        mem = None
        if entries is not None:
            flat = self.mem_vec(entries, self.emb.weight, B * T)
            mem = flat.view(B, T, -1)
        for i, b in enumerate(self.blocks):
            if mem is not None and i in self.mem_at:
                x = self.mem[str(i)](x, mem)
            x = b(x)
        h = self.nf(x)
        logits = self.head(h)
        return {"logits": logits, "h": h}

    def mem_params(self):
        return sum(p.numel() for p in self.mem.parameters()) + \
            self.order_w.numel()


def batch_entries(store, inp):
    """Sparse count read for a (B,T) batch, positions flattened B*T."""
    B, T = inp.shape
    pos, byte, w, order = store.lookup(inp[0].tolist())
    if len(pos) == 0:
        return (pos, byte, w, order)
    out = []
    for b in range(1, B):
        p2, b2, w2, o2 = store.lookup(inp[b].tolist())
        out.append((p2 + b * T, b2, w2, o2))
    allp = [pos] + [o[0] for o in out]
    # per-position weights are already normalised inside each row
    return (torch.cat(allp), torch.cat([byte] + [o[1] for o in out]),
            torch.cat([w] + [o[2] for o in out]),
            torch.cat([order] + [o[3] for o in out]))


def train_one(a):
    torch.manual_seed(a.seed)
    data = load_bytes(os.path.join(CORPUS, "train.bin"))
    val = load_bytes(os.path.join(CORPUS, "val.bin"))
    # Counts come from a disjoint half so the memory never counts the tokens
    # the model is trained on (that would be a lookup of the answer).
    half = len(data) // 2
    orders = tuple(int(x) for x in a.orders.split(","))
    counts_path = os.path.join(HERE, "counts-%d-o%s.npz" % (
        half // 1000, "".join(str(o) for o in orders)))
    if os.path.exists(counts_path):
        store = CountStore.load(counts_path)
    else:
        t0 = time.time()
        store = CountStore.from_bytes(data[:half].numpy(), orders=orders)
        store.save(counts_path)
        print("counts built %.1fs table %.1f MB" % (
            time.time() - t0, store.table_bytes() / 1e6), flush=True)
    train_data = data[half:]
    if a.arch == "mem":
        model = MemByteLM(d=a.d, layers=a.layers, heads=a.heads, ffn=a.ffn,
                          mem_layers=a.mem_layers, orders=orders,
                          scalar_gate=a.scalar_gate,
                          gate_init=a.gate_init)
    else:
        model = ByteLM(d=a.d, layers=a.layers, heads=a.heads, ffn=a.ffn)
    print("arch %s params %d (mem %d)" % (
        a.arch, n_params(model), model.mem_params() if a.arch == "mem" else 0),
        flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                           betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(a.seed + 1)
    t0 = time.time()
    curve = []
    for step in range(a.steps):
        cur = a.lr * (0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for pg in opt.param_groups:
            pg["lr"] = cur if step >= 50 else a.lr * step / 50
        ix = torch.randint(0, len(train_data) - a.seq - 1, (a.batch,),
                           generator=g)
        ids = torch.stack([train_data[i:i + a.seq + 1] for i in ix])
        inp = ids[:, :-1]
        entries = batch_entries(store, inp) if a.arch == "mem" else None
        out = model(inp, entries=entries) if a.arch == "mem" else model(inp)
        loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB),
                              ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print("step %4d loss %.4f %.0fs" % (step, float(loss.detach()),
                                               time.time() - t0), flush=True)
        if step % a.val_every == 0 and step:
            b = eval_bpb(model, val, seq=a.seq, batches=4)
            curve.append((step, b))
            print("step %4d val_bpb %.4f" % (step, b), flush=True)
            torch.save({"model": model.state_dict(), "arch": a.arch,
                        "cfg": vars(a), "val_bpb": b, "curve": curve},
                       os.path.join(RESULTS,
                                    "model-%s-%s-d%d-L%d-s%d-step%d.pt"
                                    % (a.arch, a.tag or "base", a.d, a.layers,
                                       a.seed, step)))
    b = eval_bpb(model, val, seq=a.seq, batches=8)
    curve.append((a.steps, b))
    out_path = os.path.join(RESULTS, "model-%s-%s-d%d-L%d-s%d.pt" % (
        a.arch, a.tag or "base", a.d, a.layers, a.seed))
    os.makedirs(RESULTS, exist_ok=True)
    torch.save({"model": model.state_dict(), "arch": a.arch,
                "cfg": vars(a), "val_bpb": b, "curve": curve}, out_path)
    print("FINAL %s val_bpb %.4f" % (a.arch, b), flush=True)


def recall_eval(a):
    """Planted-fact recall: a code appears in context; can the model repeat it?

    The memory variant may also read counts built from the test context
    (Dynamic Engram: no weight change, the store is swapped per prompt).
    """
    val = load_bytes(os.path.join(CORPUS, "val.bin")).numpy()
    model = ByteLM(d=a.d, layers=a.layers, heads=a.heads, ffn=a.ffn)
    ck = torch.load(os.path.join(
        RESULTS, "model-%s-%s-d%d-L%d-s%d.pt" % (
            a.arch, a.tag or "base", a.d, a.layers, a.seed)),
        map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    if a.arch == "mem":
        model = MemByteLM(d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"],
                          ffn=cfg["ffn"], mem_layers=cfg["mem_layers"],
                          orders=tuple(int(x) for x in
                                       str(cfg.get("orders", "2,3,4,5")).split(",")),
                          scalar_gate=cfg.get("scalar_gate", 0),
                          gate_init=cfg.get("gate_init", -2.0))
    model.load_state_dict(ck["model"])
    model.eval()
    rng = np.random.default_rng(a.seed)
    res = {}
    for ctx in (256, 512, 1024):
        hits = {"plain": 0, "mem": 0}
        n = a.n
        for _ in range(n):
            i = int(rng.integers(0, len(val) - ctx - 100))
            context = val[i:i + ctx].copy()
            code = "%04d" % int(rng.integers(0, 10000))
            name = "zq%d" % int(rng.integers(0, 97))
            fact = (" the secret code for %s is %s." % (name, code)).encode()
            at = int(rng.integers(0, ctx - len(fact)))
            context[at:at + len(fact)] = np.frombuffer(fact, dtype=np.uint8)
            query = (" the secret code for %s is" % name).encode()
            ids = np.concatenate([context, np.frombuffer(query, dtype=np.uint8)])
            t = torch.tensor(ids, dtype=torch.long)[None]
            store = CountStore.from_bytes(
                context, orders=tuple(int(x) for x in
                                      str(cfg.get("orders", "2,3,4,5")).split(",")))
            for mode in ("plain", "mem"):
                got = _gen(model, t, store if mode == "mem" else None, 4)
                if got == code:
                    hits[mode] += 1
        res[str(ctx)] = {k: v / n for k, v in hits.items()}
        print("ctx %4d plain %.3f mem %.3f" % (ctx, res[str(ctx)]["plain"],
                                              res[str(ctx)]["mem"]), flush=True)
    with open(os.path.join(RESULTS, "recall-%s.json" % a.arch), "w") as f:
        json.dump(res, f, indent=1)


@torch.no_grad()
def _gen(model, ids, store, n):
    out = []
    for _ in range(n):
        entries = None
        if store is not None and isinstance(model, MemByteLM):
            entries = batch_entries(store, ids)
        if entries is not None:
            logits = model(ids, entries=entries)["logits"][0, -1]
        else:
            logits = model(ids)["logits"][0, -1]
        nxt = int(logits.argmax())
        out.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    return bytes(out).decode("latin-1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "recall"])
    ap.add_argument("--arch", default="dense", choices=["dense", "mem"])
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=512)
    ap.add_argument("--mem-layers", default="-1", dest="mem_layers")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-every", type=int, default=500, dest="val_every")
    ap.add_argument("--scalar-gate", type=int, default=0, dest="scalar_gate")
    ap.add_argument("--gate-init", type=float, default=-2.0, dest="gate_init")
    ap.add_argument("--orders", default="2,3,4,5", help="count orders, e.g. 2,3,4")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    if a.cmd == "train":
        train_one(a)
    else:
        recall_eval(a)


if __name__ == "__main__":
    main()
