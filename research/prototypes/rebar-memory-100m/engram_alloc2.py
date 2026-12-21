#!/usr/bin/env python3
"""Pre-registered per-layer n-gram memory allocation / gating A/B.

Trunk: the shipped Rebar intent arm (3.08M params), FROZEN. Only the n-gram
tables, their projection and the read gates train. See PRE-REGISTRATION.md.

The memory is attached through the arm's existing per-block `mem` hook
(`model.mem[li].apply(x, state, ids=ids)`), so no repo file is edited.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(REPO, "model"))
sys.path.insert(0, os.path.join(REPO, "organ"))
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import rebarloop_fast as R  # noqa: E402

R.dev = "cpu"
EOT = 256
VOCAB = 260
MULT = 1000003
SALT = 7919
ORDERS = (2, 3, 4)
DIM = 4
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


# ---------------------------------------------------------------- memory
class IdentityMem(nn.Module):
    def apply(self, x, state, ids=None):
        return x, state


class NgramPLE(nn.Module):
    """Hashed byte n-gram table read into the residual, gated per layer."""

    def __init__(self, d, bits, gate="channel", gate_bias=-4.0, shared=None,
                 buckets=None):
        super().__init__()
        self.d = int(d)
        self.bits = int(bits)
        # buckets=None: one bucket count for every order; otherwise one count
        # per order (the proportional allocation the law predicts)
        self.bucket_counts = (tuple(int(b) for b in buckets) if buckets
                              else (1 << self.bits,) * len(ORDERS))
        self.n_buckets = max(self.bucket_counts)
        self.orders = ORDERS
        self.gate_kind = gate
        if shared is None:
            self.tables = nn.ModuleList(
                [nn.Embedding(nb, DIM)
                 for nb in self.bucket_counts])
            for t in self.tables:
                nn.init.normal_(t.weight, std=0.02)
        else:
            # plain list attribute: not registered, so the owner's parameters
            # are the only copy the optimizer sees
            self.tables = shared
        self.proj = nn.Linear(DIM * len(ORDERS), self.d, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)
        if gate == "channel":
            # per-channel gate from the hidden state; starts uniform and small
            self.gw = nn.Parameter(torch.zeros(self.d))
            self.gb = nn.Parameter(torch.full((self.d,), float(gate_bias)))
            self.gate = None
        elif gate == "scalar":
            self.gw = None
            self.gb = None
            self.gate = nn.Parameter(torch.zeros(()))
        else:
            raise ValueError("gate must be channel or scalar, got %r" % (gate,))

    def buckets(self, ids, order, n_buckets):
        B, T = ids.shape
        h = torch.zeros((B, T), dtype=torch.long, device=ids.device)
        for offset in reversed(range(order)):
            shifted = torch.zeros_like(ids)
            if offset < T:
                shifted[:, offset:] = ids[:, :T - offset]
            h = (h * MULT + shifted) % n_buckets
        return (h + order * SALT) % n_buckets

    def read(self, ids):
        parts = [t(self.buckets(ids, o, nb)) for t, o, nb
                 in zip(self.tables, self.orders, self.bucket_counts)]
        return self.proj(torch.cat(parts, dim=-1))

    def apply(self, x, state, ids=None):
        r = self.read(ids)
        if self.gate_kind == "scalar":
            g = torch.tanh(self.gate)
        else:
            g = torch.sigmoid(self.gw * x + self.gb)
        return x + g * r, state

    def table_floats(self):
        return sum(t.weight.numel() for t in self.tables)

    def owns_tables(self):
        return isinstance(self.tables, nn.ModuleList)


# ------------------------------------------------------------------ data
def load_rows(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def encode(row):
    b = bytes(row["text"], "utf-8") + b"\ntool> " + bytes(row["target"], "utf-8")
    return list(b) + [10, EOT]


def stream(rows):
    out = []
    for r in rows:
        out.extend(encode(r))
    return torch.tensor(out, dtype=torch.long)


# ------------------------------------------------------------------ arms
ARMS = {
    # name: (layers, gate, bits)
    "none": ((), None, 0),
    "L1-scalar": ((7,), "scalar", 16),
    "L1-chan": ((7,), "channel", 16),
    "L4-chan": ((1, 3, 5, 7), "channel", 14),
    "L8-scalar": (tuple(range(8)), "scalar", 13),
    "L8-chan": (tuple(range(8)), "channel", 13),
    "L8-chan-2x": (tuple(range(8)), "channel", 14),
    "L8-shared-chan": (tuple(range(8)), "channel", 16, True),
    "L4-chan-mid": ((2, 3, 4, 5), "channel", 14),
    "L8-shared-chan-2x": (tuple(range(8)), "channel", 17, True),
    # per-order buckets proportional to the distinct byte n-grams of the
    # training stream (order 2/3/4 = 1377/8704/25055), same total as bits 13
    "L8-chan-orderprop": (tuple(range(8)), "channel", 13, False,
                          (1344, 8556, 14676)),
    # exploratory, post-hoc after round 1 showed scalar above channel
    "L8-scalar-2x": (tuple(range(8)), "scalar", 14),
    # exploratory gate-init control: channel gate at sigmoid(0)=0.5, not 0.018
    "L8-chan-g0": (tuple(range(8)), "channel0", 13),
}


def attach(model, layers, gate, bits, shared=False, buckets=None,
           gate_bias=-4.0):
    mem = []
    shared_tables = None
    if shared and layers:
        shared_tables = nn.ModuleList([nn.Embedding(1 << bits, DIM)
                                       for _ in ORDERS])
        for t in shared_tables:
            nn.init.normal_(t.weight, std=0.02)
    for li in range(len(model.blocks)):
        if li in layers:
            if shared and li == layers[0]:
                # the owner registers the tables; every other layer holds a
                # plain list, invisible to the optimizer
                tab = shared_tables
            elif shared:
                tab = list(shared_tables)
            else:
                tab = None
            mem.append(NgramPLE(model.d, bits, gate=gate, shared=tab,
                                buckets=buckets, gate_bias=gate_bias))
        else:
            mem.append(IdentityMem())
    model.mem = mem
    mods = [m for m in mem if isinstance(m, NgramPLE)]
    return mods


def memory_params(mods):
    return [p for m in mods for p in m.parameters()]


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--eval-windows", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(RESULTS, "alloc_gating.json"))
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(RESULTS, exist_ok=True)

    # ---- trunk, built once and frozen
    ck = torch.load(os.path.join(REPO, "models", "rebar-intent-v3d.pt"),
                    map_location="cpu", weights_only=True)
    kw = dict(ck.get("arm_kw") or {})
    model = R.Rebar7(d=128, layers=8, heads=4, tile=1024, **kw)
    missing = model.load_state_dict(ck["model"], strict=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_trunk = sum(p.numel() for p in model.parameters())
    print(json.dumps({"trunk_params": n_trunk,
                      "missing": [k for k in missing.missing_keys
                                  if not k.startswith("copy_gate")]}), flush=True)

    # ---- data
    train = stream(load_rows("/data/ornith-byte/intent/train.jsonl"))
    val = stream(load_rows("/data/ornith-byte/intent/val.jsonl"))
    T = a.seq
    eval_windows = []
    for i in range(a.eval_windows):
        s = i * T
        if s + T + 1 > len(val):
            break
        eval_windows.append((val[s:s + T][None], val[s + 1:s + T + 1][None]))
    print(json.dumps({"train_bytes": int(train.numel()),
                      "val_bytes": int(val.numel()),
                      "eval_windows": len(eval_windows)}), flush=True)

    gen = torch.Generator().manual_seed(1234)
    starts = torch.randint(0, train.numel() - T - 2, (a.steps * a.batch,), generator=gen)

    def batch(step, bs):
        ids, tgt = [], []
        for j in range(bs):
            s = int(starts[step * bs + j])
            ids.append(train[s:s + T])
            tgt.append(train[s + 1:s + T + 1])
        return torch.stack(ids), torch.stack(tgt)

    @torch.no_grad()
    def evaluate():
        tot, n = 0.0, 0
        for ids, tgt in eval_windows:
            lg, _ = model(ids, ids_cpu=ids)
            ce = F.cross_entropy(lg.reshape(-1, VOCAB).float(),
                                tgt.reshape(-1), reduction="sum")
            tot += float(ce)
            n += tgt.numel()
        return tot / n

    seeds = [int(s) for s in a.seeds.split(",")]
    out = {}
    for arm in a.arms.split(","):
        layers, gate, bits = ARMS[arm][:3]
        shared = len(ARMS[arm]) > 3 and ARMS[arm][3]
        buckets = ARMS[arm][4] if len(ARMS[arm]) > 4 else None
        gate_kind = "channel" if gate == "channel0" else gate
        gate_bias = 0.0 if gate == "channel0" else -4.0
        out[arm] = []
        for seed in seeds:
            torch.manual_seed(seed)
            mods = attach(model, layers, gate_kind, bits, shared=shared,
                      buckets=buckets, gate_bias=gate_bias)
            floats = (sum(m.table_floats() for m in mods
                          if m.owns_tables()) if mods else 0)
            mem_params = sum(p.numel() for p in memory_params(mods))
            if not mods:
                bpb = evaluate() / math.log(2)
                out[arm].append({"seed": seed, "bpb": bpb, "ce": bpb * math.log(2),
                                 "table_floats": 0, "mem_params": 0})
                print(json.dumps({"arm": arm, "seed": seed,
                                  "bpb": round(bpb, 4)}), flush=True)
                continue
            opt = torch.optim.Adam(memory_params(mods), lr=a.lr)
            t0 = time.perf_counter()
            for step in range(a.steps):
                ids, tgt = batch(step, a.batch)
                lg, _ = model(ids, ids_cpu=ids)
                loss = F.cross_entropy(lg.reshape(-1, VOCAB).float(),
                                      tgt.reshape(-1))
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step == 0:
                    print(json.dumps({"arm": arm, "seed": seed, "step_s":
                                      round(time.perf_counter() - t0, 2)}),
                          flush=True)
            bpb = evaluate() / math.log(2)
            out[arm].append({"seed": seed, "bpb": bpb,
                             "ce": bpb * math.log(2),
                             "table_floats": floats, "mem_params": mem_params,
                             "seconds": round(time.perf_counter() - t0, 1)})
            print(json.dumps({"arm": arm, "seed": seed,
                              "bpb": round(bpb, 4),
                              "table_floats": floats}), flush=True)
            if arm in ("L8-chan", "L1-scalar") and seed == seeds[0]:
                with open(a.out, "w") as fh:
                    json.dump(out, fh, indent=1)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({"out": a.out}), flush=True)


if __name__ == "__main__":
    main()
