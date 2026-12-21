"""AnyOrderByte ablation on the Rebar 3.08M arm (CPU, general text only).

Question (finding 12, pass-2 super-transformers): at 3M parameters, does a
mixed causal / masked-span / any-order objective teach the same data from both
sides and lower held-out BPB after a causal fine-tune, or is the extra signal
unusable at this size?

Design:
  * one arm, one corpus, one step budget; only the training objective differs
  * start every arm from the same shipped checkpoint (models/rebar-intent-v3d.pt)
  * general corpus only: /data/ornith-byte/corpus/train.txt, holdout val.txt
  * streams per example:
      causal   next-byte CE over the natural window (baseline)
      span     prefix-LM infill: a 15-30% span is cut out, the remaining
               context (both sides of the gap) is put first and the span is
               appended at the end; CE only on the span positions, so those
               positions attend to the whole window with the unchanged causal
               mask
      anyorder the window's 4-byte chunks are permuted, then plain next-byte
               CE over the permuted order: every byte is predicted from a
               random subset of the other bytes, half of them to its right in
               the original text
  * mixture weights are per example (finding: 50/25/25)
  * the last `--finetune-frac` of the steps are forced causal (finding: 10%)
  * eval is always causal next-byte BPB on held-out windows, i.e. what the
    shipped decoder actually does at inference

No architecture change, so inference speed is expected to be identical; the
script times a forward pass on each saved arm to check that.

CPU only. Usage:
  TMPDIR=/data/agent-work/tmp /home/eclipse/Documents/GitHub/rebar/.venv/bin/python \
    anyorder_train.py --arm baseline --steps 1200 --seed 0 --out runs/
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "model"))

from loader import load_arm  # noqa: E402

ARM = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
CORPUS = "/data/ornith-byte/corpus/train.txt"
HOLDOUT = "/data/ornith-byte/corpus/val.txt"

MIXES = {
    "baseline": {"causal": 1.0, "span": 0.0, "anyorder": 0.0},
    "mixed": {"causal": 0.5, "span": 0.25, "anyorder": 0.25},
    "nofinetune": {"causal": 0.5, "span": 0.25, "anyorder": 0.25},
    "bidironly": {"causal": 0.0, "span": 0.5, "anyorder": 0.5},
    "spanonly": {"causal": 0.0, "span": 1.0, "anyorder": 0.0},
    "mild": {"causal": 0.75, "span": 0.125, "anyorder": 0.125},
    "anyonly": {"causal": 0.0, "span": 0.0, "anyorder": 1.0},
}


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def window_batch(data, batch, length, rng):
    """(B, L) uint8 tensor of random windows; requires len(data) > L."""
    starts = [rng.randrange(0, len(data) - length) for _ in range(batch)]
    rows = [data[s:s + length] for s in starts]
    return torch.tensor([list(r) for r in rows], dtype=torch.long)


def val_windows(data, count, length):
    rows = [data[i * length:(i + 1) * length] for i in range(count)]
    rows = [r for r in rows if len(r) == length]
    return torch.tensor([list(r) for r in rows], dtype=torch.long)


def pick_stream(mix, rng):
    r = rng.random()
    acc = 0.0
    for name, w in mix.items():
        acc += w
        if r < acc:
            return name
    return "causal"


def build_batch(windows, mix, rng, chunk=4):
    """Return (inputs, loss_mask) with inputs (B, L) and mask (B, L-1) float.

    mask[:, t] is 1 when logits[:, t] is trained against inputs[:, t+1].
    """
    B, L = windows.shape
    inp = torch.empty_like(windows)
    mask = torch.zeros(B, L - 1)
    for i in range(B):
        w = windows[i]
        stream = pick_stream(mix, rng)
        if stream == "causal":
            inp[i] = w
            mask[i, :] = 1.0
        elif stream == "span":
            s = rng.randint(max(8, int(0.15 * L)), max(9, int(0.30 * L)))
            start = rng.randint(0, L - s)
            span = w[start:start + s]
            ctx = torch.cat([w[:start], w[start + s:]])
            inp[i] = torch.cat([ctx, span])
            # target byte j sits at input index L-s+j, predicted by logit L-s-1+j
            mask[i, L - s - 1:L - 1] = 1.0
        else:  # anyorder: permute chunks, then ordinary next-byte CE
            n = L // chunk
            perm = torch.randperm(n)
            idx = torch.cat([torch.arange(c * chunk, (c + 1) * chunk) for c in perm])
            inp[i] = w[idx]
            mask[i, :] = 1.0
    return inp, mask


@torch.no_grad()
def evaluate(model, vals, batch=16):
    model.eval()
    total, count = 0.0, 0
    for i in range(0, vals.shape[0], batch):
        ids = vals[i:i + batch]
        logits = model(ids)[0]
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                            ids[:, 1:].reshape(-1), reduction="sum")
        total += float(ce)
        count += ids[:, 1:].numel()
    model.train()
    nats = total / count
    return {"nats_per_byte": nats, "bpb": nats / math.log(2),
            "ppl": math.exp(nats), "bytes": count}


def lr_at(step, total, base, warmup=20):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="baseline", choices=sorted(MIXES))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--finetune-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--val-windows", type=int, default=256)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    train_data = read_bytes(CORPUS)
    val_data = read_bytes(HOLDOUT)
    vals = val_windows(val_data, args.val_windows, args.length)

    model, _ck = load_arm(ARM)
    model.train()
    model.requires_grad_(True)
    nparam = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    mix = MIXES[args.arm]
    finetune_start = int(args.steps * (1.0 - args.finetune_frac))
    if args.arm == "nofinetune":
        finetune_start = args.steps

    name = args.arm + (("-" + args.tag) if args.tag else "") + "-s%d" % args.seed
    log = {"arm": args.arm, "seed": args.seed, "steps": args.steps,
           "batch": args.batch, "length": args.length, "lr": args.lr,
           "mix": mix, "finetune_start": finetune_start,
           "chunk": args.chunk, "params": nparam,
           "corpus_bytes": len(train_data), "val_windows": int(vals.shape[0]),
           "initial": None, "curve": [], "final": None, "train_seconds": 0.0}
    log["initial"] = evaluate(model, vals)

    t_start = time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr)
        cur_mix = mix if step < finetune_start else {"causal": 1.0}
        windows = window_batch(train_data, args.batch, args.length, rng)
        inp, mask = build_batch(windows, cur_mix, rng, chunk=args.chunk)
        logits = model(inp)[0]
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                            inp[:, 1:].reshape(-1), reduction="none")
        ce = ce.reshape(inp.shape[0], -1) * mask
        loss = ce.sum() / mask.sum().clamp(min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = evaluate(model, vals)
            ev["step"] = step + 1
            ev["train_loss"] = float(loss)
            ev["seconds"] = round(time.time() - t_start, 1)
            log["curve"].append(ev)
            print("%-16s %4d  bpb %.4f  ppl %8.2f  train %.4f  %5.1fs"
                  % (name, step + 1, ev["bpb"], ev["ppl"], float(loss),
                     ev["seconds"]), flush=True)
    log["train_seconds"] = round(time.time() - t_start, 1)
    log["final"] = log["curve"][-1] if log["curve"] else evaluate(model, vals)

    # inference behaviour: one full causal forward, timed (same shape both arms)
    model.eval()
    probe = vals[:8]
    with torch.no_grad():
        model(probe)  # warmup
        t0 = time.time()
        for _ in range(5):
            model(probe)
        fwd = (time.time() - t0) / 5
    log["inference_forward_seconds_b8_l128"] = round(fwd, 4)
    log["inference_bytes_per_second"] = round(probe.numel() / fwd, 1)

    ckpt = os.path.join(args.out, name + ".pt")
    torch.save({"model": model.state_dict(), "log": log}, ckpt)
    with open(os.path.join(args.out, name + ".json"), "w") as fh:
        json.dump(log, fh, indent=1)
    print(json.dumps({k: log[k] for k in ("arm", "seed", "final",
                                         "inference_bytes_per_second")},
                     indent=1))


if __name__ == "__main__":
    main()
