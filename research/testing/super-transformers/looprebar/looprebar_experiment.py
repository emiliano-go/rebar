#!/usr/bin/env python3
"""LoopReBar (super-transformers method 2) on the real 3.08M Rebar arm.

Applies the block stack twice, with a learned loop blend + input injection
(the "learned loop embedding") and optional latent workspace slots, then
measures held-out byte perplexity, elastic depth (k=1 vs k=2), speed and
parameter count against a continued-training baseline.

CPU-only. One torch thread: the arm's own eval harness documents that the
default thread pool spends more time synchronising than computing at this
size (measured here: 155 s/step at 8 threads vs ~2 s/step at 1 thread).

    python looprebar_experiment.py --steps 200 --arms base loop2 loopws

Writes results.json next to this file after every arm.
"""
import argparse
import json
import os
import resource
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/data/agent-work/wt-test-supertrans-loop"
MODEL_DIR = os.path.join(ROOT, "model")
CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from loader import load_arm  # noqa: E402
from loop_workspace import LatentWorkspace  # noqa: E402

T = 128          # sequence length: the arm's trained window
BATCH = 4
VOCAB = 260
SEED = int(os.environ.get("LOOPREBAR_SEED", 1234))


def build_intent_corpus():
    """The arm's own distribution: text -> canonical command rows, held out by
    the shipped split (train.jsonl / val.jsonl). Scored as a byte stream."""
    import json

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


def build_corpus(kind="repo"):
    if kind == "intent":
        return build_intent_corpus()
    """Byte-level train/val text from this checkout, split by file name hash.

    Deterministic and self-contained: no download, no dataset path outside the
    repository. Markdown and Python source are both ordinary byte streams to a
    byte-level model.
    """
    roots = [os.path.join(ROOT, "docs"),
             os.path.join(ROOT, "model"),
             os.path.join(ROOT, "training"),
             os.path.join(ROOT, "README.md"),
             os.path.join(ROOT, "AGENTS.md")]
    files = []
    for root in roots:
        if os.path.isfile(root):
            files.append(root)
            continue
        for dirpath, _dirnames, names in os.walk(root):
            for name in names:
                if name.endswith((".md", ".py")):
                    files.append(os.path.join(dirpath, name))
    files.sort()
    train, val = bytearray(), bytearray()
    for path in files:
        try:
            raw = open(path, "rb").read()
            raw.decode("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if sum(raw) % 5 == 0:          # ~20% of files held out, by content
            val.extend(raw)
            val.extend(b"\n")
        else:
            train.extend(raw)
            train.extend(b"\n")
    return (torch.frombuffer(bytes(train), dtype=torch.uint8).long(),
            torch.frombuffer(bytes(val), dtype=torch.uint8).long())


def batch_of(stream, gen=None, batch=BATCH, t=T):
    if gen is None:
        starts = torch.arange(0, batch * t, t)
    else:
        starts = torch.randint(0, len(stream) - t - 1, (batch,), generator=gen)
    x = torch.stack([stream[s:s + t] for s in starts])
    y = torch.stack([stream[s + 1:s + t + 1] for s in starts])
    return x, y


@torch.no_grad()
def evaluate(model, val, k, max_windows=48):
    model.eval()
    total, count = 0.0, 0
    n = min(max_windows, len(val) // T)
    for w in range(n):
        s = w * T
        x = val[s:s + T][None]
        y = val[s + 1:s + T + 1][None]
        logits, _ = model(x)
        total += F.cross_entropy(logits.reshape(-1, VOCAB),
                                y.reshape(-1), reduction="sum").item()
        count += y.numel()
    ce = total / count
    return {"ce": ce, "ppl": float(torch.tensor(ce).exp()), "bytes": count}


@torch.no_grad()
def speed(model, k, reps=3):
    model.eval()
    x = torch.randint(0, 256, (1, T))
    model(x)                                   # warmup / mask build
    t0 = time.perf_counter()
    for _ in range(reps):
        model(x)
    dt = time.perf_counter() - t0
    return {"seconds_per_128_bytes": dt / reps,
            "bytes_per_second": round(T * reps / dt, 1)}


def attach_loop(model, slots=0):
    """Learned loop blend + input injection (the loop embedding), and
    optionally the workspace slots. Mirrors Rebar6(loop=1, workspace_slots=m)."""
    d = model.d
    model.loop_enabled = True
    model.loop_max = 8
    model.loop_gate = nn.Parameter(torch.zeros(8, d))
    model.loop_inject = nn.Parameter(torch.zeros(8, d))
    model.loop_proj = nn.Linear(d, d, bias=False)
    nn.init.eye_(model.loop_proj.weight)
    model.workspace = LatentWorkspace(d, slots) if slots else None
    model.think_mode = "loop"


def configure_depth(model, arm, k):
    # v6 only honours n_passes under think_mode='naive' (range(npass if
    # tmode == "naive" else 1)): with the default "off" a pass count above one
    # is silently ignored. Measured the hard way: the first sweep's
    # loop2naive arm trained bit-identically to base.
    if arm in ("base", "loop2naive"):
        model.think_mode = "naive" if k > 1 else "off"
        model.n_passes = k
    else:
        model.think_mode = "loop"
        model.think_steps = k


def make_arm(name):
    model, _ck = load_arm(CKPT)
    for p in model.parameters():
        p.requires_grad_(True)
    if name == "loop2":
        attach_loop(model, slots=0)
    elif name == "loopws":
        attach_loop(model, slots=8)
    return model


def param_groups(model):
    """Pretrained weights keep a low rate; zero-init loop/workspace params get
    a high one, otherwise they cannot leave zero inside a short budget."""
    new, old = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(("loop_gate", "loop_inject", "loop_proj", "workspace")):
            new.append(p)
        else:
            old.append(p)
    groups = [{"params": old, "lr": 1e-4}]
    if new:
        groups.append({"params": new,
                       "lr": float(os.environ.get("LOOPREBAR_NEW_LR", "1e-3"))})
    return groups


def train_one(name, steps, train_ids, val_ids, log):
    torch.manual_seed(SEED)
    model = make_arm(name)
    params = sum(p.numel() for p in model.parameters())
    zero = {}
    configure_depth(model, name, 2)
    zero["k2"] = evaluate(model, val_ids, 2)
    configure_depth(model, name, 1)
    zero["k1"] = evaluate(model, val_ids, 1)
    if name in ("base", "loop2naive"):
        # a pass count that does not change the forward is the bug this sweep
        # already hit once; keep the check in the result rather than in a head
        assert zero["k1"]["ce"] != zero["k2"]["ce"], \
            "n_passes=2 did not change the forward"
    else:
        # zero-init loop/workspace gates: two passes must equal one at init
        assert abs(zero["k1"]["ce"] - zero["k2"]["ce"]) < 1e-12, \
            "loop gates are not zero at init"
    model.train()
    opt = torch.optim.AdamW(param_groups(model), lr=1e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps,
                                                      eta_min=1e-5)
    gen = torch.Generator().manual_seed(SEED)
    configure_depth(model, name, 2 if name != "base" else 1)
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
    train_time = time.time() - t0
    model.eval()
    out = {"arm": name, "params": params, "steps": steps,
           "train_seconds": round(train_time, 1),
           "train_loss_first": losses[0], "train_loss_last": losses[-1],
           "zero_shot": zero, "after": {}}
    for k in (1, 2):
        configure_depth(model, name, k)
        out["after"][f"k{k}"] = evaluate(model, val_ids, k)
        out["after"][f"k{k}"]["speed"] = speed(model, k)
    out["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    gates = {}
    if getattr(model, "loop_enabled", False):
        gates["loop_gate_abs"] = float(model.loop_gate.abs().mean())
        gates["loop_inject_abs"] = float(model.loop_inject.abs().mean())
        gates["loop_proj_delta"] = float(
            (model.loop_proj.weight - torch.eye(model.d)).abs().mean())
    if getattr(model, "workspace", None) is not None:
        gates["workspace_write_gate"] = float(model.workspace.write_gate)
        gates["workspace_read_gate"] = float(model.workspace.read_gate)
        gates["workspace_slot_norm"] = float(
            model.workspace.slots.norm(dim=-1).mean())
    out["gates"] = gates
    del model
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="repo", choices=["repo", "intent"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--arms", nargs="+",
                    default=["base", "loop2naive", "loop2", "loopws"])
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)

    def log(msg):
        print(msg, flush=True)

    train_ids, val_ids = build_corpus(args.corpus)
    log("corpus %s: train %d bytes, val %d bytes"
        % (args.corpus, len(train_ids), len(val_ids)))
    results = {"config": {"checkpoint": CKPT, "steps": args.steps,
                          "batch": BATCH, "seq": T, "seed": SEED,
                          "threads": 1, "corpus": args.corpus,
                          "corpus_train_bytes": len(train_ids),
                          "corpus_val_bytes": len(val_ids)},
               "arms": {}}
    if os.path.exists(args.out):
        results["arms"] = json.load(open(args.out)).get("arms", {})
    for name in args.arms:
        log("arm %s" % name)
        results["arms"][name] = train_one(name, args.steps, train_ids,
                                         val_ids, log)
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
    log(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
