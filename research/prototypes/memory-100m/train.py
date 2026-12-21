#!/usr/bin/env python3
"""Train the Rebar-Memory PoC arms on CPU and record bpc / params / FLOPs.

Arms: dense, count, ple, both, shuffle (count table rows permuted), dense2x.
Pre-registration: PRE_REG.md. Writes results/train_<arm>_s<seed>.json.
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from memlib import MemoryLM, build_counts, load_corpus  # noqa: E402

CORPUS_DIR = "/data/agent-work/wt-super-transformers/research/prototypes/super-transformers/data/text"
RESULTS = os.path.join(HERE, "results")
TMP = os.environ.get("TMPDIR", "/data/agent-work/tmp")
NAMES = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "gamma", "harbor",
         "indigo", "juniper", "kestrel", "lumen", "maple", "nimbus", "onyx", "pearl"]


def text_batch(data, B, T, gen):
    ix = torch.randint(len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64)) for i in ix])
    return x, y


def recall_example(rng, corpus, T, max_dist):
    code = "".join(rng.choice("0123456789") for _ in range(5))
    fact = "the access code: %s . " % code
    q = "question: what is the access code? access code: "
    dist = rng.randint(8, max_dist)
    need = len(fact) + len(q) + len(code) + 2
    if need >= T:
        return None
    span = min(dist, T - need)
    start = rng.randint(0, max(1, len(corpus) - span))
    filler = bytes(corpus[start:start + span]).decode("latin-1")
    s = fact + filler + "\n" + q + code + "\n"
    ids = np.frombuffer(s.encode("latin-1")[:T], dtype=np.uint8).astype(np.int64)
    x = np.zeros(T, dtype=np.int64)
    y = np.full(T, -100, dtype=np.int64)
    x[:len(ids)] = ids
    y[:len(ids) - 1] = ids[1:]
    return x, y, span


def make_recall_set(corpus, T, max_dist, n=256, seed=0):
    rng = random.Random(seed)
    out, fails = [], 0
    while len(out) < n:
        e = recall_example(rng, corpus, T, max_dist)
        if e:
            out.append(e)
            fails = 0
        else:
            fails += 1
            if fails > 100:
                raise SystemExit("recall example does not fit ctx=%d" % T)
    return out


def recall_batch(recall_set, B, gen, max_dist=None):
    pool = [e for e in recall_set if e[2] <= max_dist] if max_dist is not None else recall_set
    pool = pool or recall_set
    ix = torch.randint(len(pool), (B,), generator=gen)
    xs = np.stack([pool[int(i)][0] for i in ix])
    ys = np.stack([pool[int(i)][1] for i in ix])
    return torch.from_numpy(xs), torch.from_numpy(ys)


@torch.no_grad()
def eval_bpc(model, data, B, T, gen, batches=20):
    model.eval()
    tot, n = 0.0, 0
    for _ in range(batches):
        x, y = text_batch(data, B, T, gen)
        x, y = x.to(next(model.parameters()).device), y.to(next(model.parameters()).device)
        logits = model(x)
        tot += float(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)))
        n += 1
    model.train()
    return tot / n / math.log(2)


def param_groups(model):
    return [p for p in model.parameters() if p.requires_grad]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="dense")
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--corpus-limit", type=int, default=3_000_000)
    ap.add_argument("--order", type=int, default=1 << 16)
    ap.add_argument("--topj", type=int, default=8)
    ap.add_argument("--d-e", type=int, default=16)
    ap.add_argument("--recall-frac", type=float, default=0.1)
    ap.add_argument("--recall-dist", type=int, default=96)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--tag", default="")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--backbone", default="attn")
    ap.add_argument("--moe", action="store_true")
    ap.add_argument("--n-exp", type=int, default=4)
    ap.add_argument("--moe-hidden", type=int, default=None)
    ap.add_argument("--copy-gate-sup", type=float, default=0.0)
    ap.add_argument("--recall-curriculum", action="store_true")
    ap.add_argument("--recall-ctx", type=int, default=0)
    ap.add_argument("--scalar-gate", action="store_true")
    ap.add_argument("--copy-mode", default="always")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    gen = torch.Generator().manual_seed(args.seed)
    files = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.txt")))
    corpus = load_corpus(files, limit=args.corpus_limit)
    cut = int(len(corpus) * 0.9)
    train_data, val_data = corpus[:cut], corpus[cut:]
    recall_set = make_recall_set(train_data, args.ctx, args.recall_dist, seed=args.seed)
    if args.recall_frac > 0:
        joined = b"".join(bytes(int(v) for v in e[0]) for e in recall_set)
        train_data = np.concatenate([train_data, np.frombuffer(joined, dtype=np.uint8)])
    print("corpus", len(corpus), "train", len(train_data), "val", len(val_data),
          "recall_set", len(recall_set), flush=True)

    kind = args.arm
    tables = {}
    if kind in ("copy", "both", "shuffle"):
        tables = build_counts(train_data, ns=(2, 3), order=args.order, topj=args.topj)
        if kind == "shuffle":
            rng = np.random.default_rng(0)
            for n, t in tables.items():
                perm = rng.permutation(len(t.keys))
                t.toks = t.toks[perm]
                t.probs = t.probs[perm]
                t.toks_t = torch.from_numpy(t.toks)
                t.probs_t = torch.from_numpy(t.probs)
        print("tables", {n: t.table_bytes for n, t in tables.items()}, flush=True)
    mem_kind = {"dense": "none", "dense2x": "none", "copy": "copy",
                "shuffle": "copy", "ple": "ple", "both": "both"}[kind]

    mlp = args.mlp or 4 * args.d
    layers = args.layers * (2 if args.arm == "dense2x" else 1)
    if args.backbone == "mamba":
        layer_types = ["mamba"] * layers
    elif args.backbone == "hybrid":
        layer_types = ["mamba"] * layers
        for i in range(0, layers, 6):
            layer_types[i] = "attn"
    else:
        layer_types = ["attn"] * layers
    model = MemoryLM(d=args.d, layers=layers, heads=args.heads, ctx=args.ctx, mlp=mlp,
                     mem_kind=mem_kind, ns=(2, 3), order=args.order, topj=args.topj,
                     d_e=args.d_e, tables=tables, layer_types=layer_types,
                     use_moe=args.moe, n_exp=args.n_exp, moe_hidden=args.moe_hidden,
                     gate_scalar=args.scalar_gate, copy_mode=args.copy_mode)
    # matched active parameters: the dense/dense2x controls get the gate budget
    # back as MLP width, so a memory win is not just extra parameters.
    if args.arm == "dense" and args.backbone == "attn" and not args.moe:
        ref = MemoryLM(d=args.d, layers=layers, heads=args.heads, ctx=args.ctx, mlp=mlp,
                       mem_kind="both", ns=(2, 3), order=args.order, topj=args.topj,
                       d_e=args.d_e, tables={})
        extra = ref.active_params() - model.active_params()
        add = max(0, round(extra / (2 * args.d * layers)))
        model = MemoryLM(d=args.d, layers=layers, heads=args.heads, ctx=args.ctx,
                         mlp=mlp + add, mem_kind="none", ns=(2, 3), order=args.order,
                         topj=args.topj, d_e=args.d_e, tables={})
    model.to(dev)
    for t in tables.values():
        t.to(dev)
    n_active = model.active_params()
    n_table = model.table_params()
    tbytes = model.table_bytes()
    print("arm", args.arm, "layers", layers, "backbone", args.backbone, "moe", args.moe,
          "active", n_active, "table_params", n_table, "table_bytes", tbytes, flush=True)

    opt = torch.optim.AdamW(param_groups(model), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    t0 = time.time()
    hist = []
    for step in range(1, args.steps + 1):
        use_recall = torch.rand(1, generator=gen).item() < args.recall_frac
        if use_recall:
            maxd = None
            if args.recall_curriculum:
                frac = step / args.steps
                maxd = min(args.recall_dist, int(8 + frac * args.recall_dist))
            x, y = recall_batch(recall_set, args.batch, gen, maxd)
        else:
            x, y = text_batch(train_data, args.batch, args.ctx, gen)
        x, y = x.to(dev), y.to(dev)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), ignore_index=-100)
        if args.copy_gate_sup and getattr(model, "copy_aux", None) is not None:
            g, ptok, pprob = model.copy_aux
            want = ((ptok == y) & (pprob > 0) & (y >= 0)).float()
            w = (pprob > 0).float()
            bce = F.binary_cross_entropy(g.clamp(1e-4, 1 - 1e-4), want, weight=w)
            loss = loss + args.copy_gate_sup * bce
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            bpc = eval_bpc(model, val_data, args.batch, args.ctx, gen)
            hist.append({"step": step, "loss": loss.item(), "val_bpc": bpc,
                         "elapsed_s": time.time() - t0})
            print(hist[-1], flush=True)
    # FLOPs accounting (per training step, forward+backward)
    tokens = args.batch * args.ctx
    trunk_f = 6 * n_active * tokens
    mem_f = 0.0
    if mem_kind != "none":
        per_tok = (2 * args.d * args.d * layers            # mem_proj
                   + 2 * args.d * args.d * layers          # gate
                   + (2 * args.topj * args.d if tables else 0))  # gather+weight
        mem_f = 2 * per_tok * tokens
    report = {
        "arm": args.arm, "seed": args.seed, "d": args.d, "layers": layers,
        "heads": args.heads, "mlp": mlp,
        "ctx": args.ctx, "batch": args.batch, "steps": args.steps, "lr": args.lr,
        "active_params": n_active, "table_params": n_table, "table_bytes": tbytes,
        "counter_bytes": tbytes, "flops_step": trunk_f + mem_f,
        "trunk_flops_step": trunk_f, "mem_flops_step": mem_f,
        "mem_flops_frac": mem_f / trunk_f if trunk_f else 0.0,
        "history": hist, "final_val_bpc": hist[-1]["val_bpc"] if hist else None,
        "elapsed_s": time.time() - t0, "corpus_bytes": int(len(corpus)),
        "tag": args.tag, "device": str(dev), "backbone": args.backbone,
        "layer_types": layer_types, "moe": bool(args.moe),
    }
    out = os.path.join(RESULTS, "train_%s_s%d%s.json" % (args.arm, args.seed, args.tag))
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    torch.save({"state": model.state_dict(), "args": vars(args), "tables": tables},
               os.path.join(RESULTS, "ckpt_%s_s%d%s.pt" % (args.arm, args.seed, args.tag)))
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
