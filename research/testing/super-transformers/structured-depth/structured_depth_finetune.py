#!/usr/bin/env python3
"""Candidate 13 StructuredDepth: does a Monarch FFN plus extra depth beat
the dense arm at equal parameters?

Four arms, same corpus, same batches, same seed, 200 steps of continued
training from the shipped 3.08M intent arm (CPU, one thread):

  base    dense 8 layers, 512-wide SwiGLU (the shipped arm, continued)
  st8     Monarch FFN (block 64, 2 stages), 8 layers
  st11    Monarch FFN, 11 layers (the freed parameters spent on depth)
  wide8   dense 8 layers with FFN width 704 (the freed parameters spent on
          width, the candidate's third arm / prediction 3)

The structured FFN is initialised by distilling each block's dense FFN on
calibration windows before training, so the arm starts as an approximation of
the shipped function instead of random noise. Added blocks are wrapped in a
zero-initialised residual scale, so at step 0 they are exactly the identity and
the arm equals its 8-layer self.

    TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python \
        research/testing/super-transformers/structured-depth/structured_depth_finetune.py \
        --steps 200 --arms base st8 st11 wide8
"""
import argparse
import copy
import json
import os
import resource
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/agent-work/wt-test-supertrans-structured"
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, os.path.join(ROOT, "research", "prototypes", "super-transformers"))

from loader import load_arm                      # noqa: E402
from monarch_ffn import DenseSwiGLU, StructuredSwiGLU  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
T, BATCH, VOCAB = 128, 4, 260
SEED = int(os.environ.get("STDEPTH_SEED", 1234))
BLOCK, STAGES = 64, 2
FFN_WIDE = 704


def build_intent_corpus():
    def read(path):
        out = bytearray()
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                out.extend((row.get("text") or "").encode())
                out.extend(b"\n")
                out.extend((row.get("target") or "").encode())
                out.extend(b"\n")
        return torch.frombuffer(bytes(out), dtype=torch.uint8).long()

    base = "/data/ornith-byte/intent"
    return (read(os.path.join(base, "train.jsonl")),
            read(os.path.join(base, "val.jsonl")))


def batch_of(stream, gen=None, batch=BATCH, t=T):
    if gen is None:
        starts = torch.arange(0, batch * t, t)
    else:
        starts = torch.randint(0, len(stream) - t - 1, (batch,), generator=gen)
    x = torch.stack([stream[s:s + t] for s in starts])
    y = torch.stack([stream[s + 1:s + t + 1] for s in starts])
    return x, y


@torch.no_grad()
def evaluate(model, val, max_windows=48):
    model.eval()
    total, count = 0.0, 0
    n = min(max_windows, len(val) // T)
    for w in range(n):
        s = w * T
        x = val[s:s + T][None]
        y = val[s + 1:s + T + 1][None]
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1),
                                reduction="sum").item()
        count += y.numel()
    ce = total / count
    return {"ce": ce, "ppl": float(torch.tensor(ce).exp()), "bytes": count}


@torch.no_grad()
def speed(model, reps=10):
    model.eval()
    x = torch.randint(0, 256, (1, T))
    model(x)
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(reps):
            model(x)
        best = min(best, (time.perf_counter() - t0) / reps)
    return {"ms_per_128_bytes": best * 1e3, "bytes_per_second": T / best}


class ScaledBlock(nn.Module):
    """A block whose residual write is scaled by a learned alpha (0 = identity).

    Everything else - attributes and the forward signature - is the wrapped
    block's, so Rebar6's _run_block drives it unchanged.
    """

    def __init__(self, blk):
        super().__init__()
        self.blk = blk
        self.alpha = nn.Parameter(torch.zeros(()))

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "blk" or name.startswith("_"):
                raise
            return getattr(self.blk, name)

    def forward(self, x, *a, **kw):
        y, k, v = self.blk(x, *a, **kw)
        return x + self.alpha * (y - x), k, v


@torch.no_grad()
def capture_ffn_io(model, xs):
    io = {li: {"x": [], "y": []} for li in range(len(model.blocks))}
    handles = []
    for li, blk in enumerate(model.blocks):
        def hook(mod, inp, out, li=li):
            io[li]["x"].append(inp[0].detach().reshape(-1, model.d))
            io[li]["y"].append(out.detach().reshape(-1, model.d))
        handles.append(blk.mlp.register_forward_hook(hook))
    model.eval()
    for x in xs:
        model(x[None])
    for h in handles:
        h.remove()
    return {li: (torch.cat(v["x"]), torch.cat(v["y"])) for li, v in io.items()}


def distill_init(model, io, steps=300, batch=1024, seed=0):
    """Fit every block's structured FFN to its dense FFN's captured IO."""
    fitted = []
    for li, blk in enumerate(model.blocks):
        X, Y = io[li]
        mod = blk.mlp
        torch.manual_seed(seed + li)
        opt = torch.optim.Adam(mod.parameters(), lr=2e-3)
        gen = torch.Generator().manual_seed(seed + li)
        n = X.shape[0]
        for _ in range(steps):
            idx = torch.randint(0, n, (min(batch, n),), generator=gen)
            loss = F.mse_loss(mod(X[idx]), Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = ((mod(X) - Y).norm() / Y.norm()).item()
        fitted.append(err)
        print("    distill block %d rel_err %.4f" % (li, err), flush=True)
    return fitted


def mlp_blocks(model):
    return list(model.blocks)


def make_arm(name, cal_x=None, distill_steps=300):
    model, _ = load_arm(CKPT)
    for p in model.parameters():
        p.requires_grad_(True)
    new_prefixes = ()
    if name in ("st8", "st11"):
        # capture the DENSE FFN's input/output before swapping it out
        io = capture_ffn_io(model, cal_x) if cal_x is not None else None
        for blk in model.blocks:
            blk.mlp = StructuredSwiGLU(model.d, 512, block=BLOCK, stages=STAGES)
        new_prefixes = ("mlp.w1.weights", "mlp.w3.weights", "mlp.w2.weights")
    elif name == "wide8":
        for blk in model.blocks:
            dense = blk.mlp
            wide = DenseSwiGLU(model.d, FFN_WIDE)
            # extra units: small random on BOTH factors. Zero-init on both
            # sides is a dead unit (h = silu(0)*0 = 0 and every gradient term
            # carries the other zero factor), measured as base-identical loss.
            nn.init.kaiming_uniform_(wide.w1.weight[512:], a=5 ** 0.5)
            nn.init.kaiming_uniform_(wide.w3.weight[512:], a=5 ** 0.5)
            nn.init.kaiming_uniform_(wide.w2.weight[:, 512:], a=5 ** 0.5)
            with torch.no_grad():
                wide.w1.weight[:512] = dense.w1.weight
                wide.w3.weight[:512] = dense.w3.weight
                wide.w2.weight[:, :512] = dense.w2.weight
            blk.mlp = wide
        new_prefixes = ("mlp.w1.weight", "mlp.w3.weight", "mlp.w2.weight")
    if name != "base" and cal_x is not None and name in ("st8", "st11"):
        print("  distilling structured FFN into the arm", flush=True)
        distill_init(model, io, steps=distill_steps)
    if name == "st11":
        for _ in range(3):
            nb = copy.deepcopy(model.blocks[6])
            model.blocks.append(ScaledBlock(nb))
            model.pool.routers.append(copy.deepcopy(model.pool.routers[6]))
        # the cross-layer z mixture has one logit per block; new blocks enter
        # at -30 so their softmax weight is ~0 and the mixture is unchanged
        # at init (the alpha scales already make the blocks identity).
        old = model.zp_w.detach()
        model.zp_w = nn.Parameter(torch.cat([old, torch.full((3,), -30.0)]))
    return model, new_prefixes


def param_groups(model, structured=False):
    """Pretrained weights keep the arm's own 1e-4; the structured FFN (a fresh
    approximation of it) 3e-4; the zero-init residual scales 1e-3 so they can
    leave zero inside a 200-step budget."""
    groups = {"old": [], "structured": [], "fresh": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".alpha"):
            groups["fresh"].append(p)
        elif structured and ".mlp.w" in n:
            groups["structured"].append(p)
        else:
            groups["old"].append(p)
    out = [{"params": groups["old"], "lr": 1e-4}]
    if groups["structured"]:
        out.append({"params": groups["structured"], "lr": 3e-4})
    if groups["fresh"]:
        out.append({"params": groups["fresh"], "lr": 1e-3})
    return out


def train_one(name, steps, train_ids, val_ids, cal_x, log, distill_steps=300):
    torch.manual_seed(SEED)
    t_build = time.time()
    model, new_prefixes = make_arm(name, cal_x, distill_steps)
    params = sum(p.numel() for p in model.parameters())
    log("  built %s: %d params (%.1fs)" % (name, params, time.time() - t_build))
    zero = evaluate(model, val_ids)
    model.train()
    opt = torch.optim.AdamW(param_groups(model, structured=name != "base" and
                                        name != "wide8"),
                           lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps,
                                                      eta_min=1e-5)
    gen = torch.Generator().manual_seed(SEED)
    t0 = time.time()
    losses = []
    for step in range(steps):
        x, y = batch_of(train_ids, gen)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if (step + 1) % 25 == 0 or step == 0:
            log("  %s step %d/%d loss %.4f (%.1fs)"
                % (name, step + 1, steps, losses[-1], time.time() - t0))
    out = {"arm": name, "params": params, "steps": steps,
           "train_seconds": round(time.time() - t0, 1),
           "train_loss_first": losses[0], "train_loss_last": losses[-1],
           "zero_shot": zero, "after": evaluate(model, val_ids),
           "speed": speed(model),
           "peak_rss_mb": round(resource.getrusage(
               resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
    alphas = [float(b.alpha) for b in model.blocks if isinstance(b, ScaledBlock)]
    if alphas:
        out["residual_alphas"] = alphas
    del model
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--arms", nargs="+",
                    default=["base", "st8", "st11", "wide8"])
    ap.add_argument("--distill-steps", type=int, default=300)
    ap.add_argument("--out", default=os.path.join(HERE, "finetune.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)

    def log(msg):
        print(msg, flush=True)

    train_ids, val_ids = build_intent_corpus()
    cal_x = torch.stack([val_ids[i * T:(i + 1) * T] for i in range(64)])
    log("corpus intent: train %d bytes, val %d bytes"
        % (len(train_ids), len(val_ids)))
    results = {"config": {"checkpoint": CKPT, "steps": args.steps,
                          "batch": BATCH, "seq": T, "seed": SEED,
                          "block": BLOCK, "stages": STAGES,
                          "wide_ffn": FFN_WIDE},
               "arms": {}}
    if os.path.exists(args.out):
        results["arms"] = json.load(open(args.out)).get("arms", {})
    for name in args.arms:
        log("arm %s" % name)
        results["arms"][name] = train_one(name, args.steps, train_ids, val_ids,
                                         cal_x, log, args.distill_steps)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
    log(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
