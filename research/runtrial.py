"""Run one or more thinking arms against the same eval, on the same data.

Why this file exists: three mechanisms are being priced against each other
(multi-token prediction, trained looped depth, GRPO on a byte reward). If each
grew its own trainer they would disagree about the eval set, the eval_n, the
step budget and the warm start, and the resulting table would compare four
different experiments. One skeleton, one `eval_ce`, one checkpoint writer.

Arm contract (each arm is a module named arm_<name>.py):

    NAME = "mtp"
    INFER_PASSES = 1                      # optional, default 1

    def build(model) -> int:
        '''Attach any new parameters to `model` in place and return how many.
        Registering them on the model keeps them in model.parameters() so the
        single optimiser in this file covers them.'''

    def step(model, ids, opt, ctx) -> dict[str, float]:
        '''One optimisation step on the batch `ids` (already on device).
        Owns zero_grad/backward/step. Returns floats to log.'''

ctx carries: pidx, accum, rng, seq, vocab, device, pc_weight, step.

Arms compose: `--arms mtp,loop` runs each build() then chains each step() per
batch (one backward per arm), so a combination is the arms summed, not a new
mechanism invented for the occasion.
"""
import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from byte_agent.shards import TargetDataset  # noqa: E402
from textshards import PlainDataset  # noqa: E402
from v6 import Rebar6, PersistentIndex  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402

dev = "cuda"
VOCAB = 260


def open_ds(path, seq_len):
    fmt = json.loads((Path(path) / "manifest.json").read_text()).get("format", "")
    cls = PlainDataset if fmt == "plain-symbols-v1" else TargetDataset
    return cls(path, seq_len=seq_len)


def build_model(a):
    heads = max(1, a.d // 32)
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES[a.arm])
    model = Rebar6(d=a.d, layers=a.layers, heads=heads, tile=a.tile, **kw).to(dev)
    return model, heads, kw


def load_init(model, path, strict):
    ck = torch.load(path, map_location=dev, weights_only=False)
    missing, unexpected = model.load_state_dict(ck["model"], strict=bool(strict))
    print("init %s arch=%s steps=%s val_ce=%s"
          % (path, ck.get("arch"), ck.get("steps"), ck.get("val_ce")), flush=True)
    if missing or unexpected:
        print("init non-strict: missing=%s unexpected=%s"
              % (list(missing)[:6], list(unexpected)[:6]), flush=True)
    return ck


def eval_ce(model, va, n, pidx, passes=1):
    """Identical in shape to runwide.eval_ce, with the pass count pinned.

    Pinned because a looped arm would otherwise be scored at whatever pass count
    it last trained at, and a smaller CE would then be indistinguishable from
    "more inference compute" rather than "a better model".
    """
    prev = getattr(model, "n_passes", 1)
    model.n_passes = passes
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for i in range(n):
            ids = torch.as_tensor(va[i % len(va)][0])[: model_tile(model)][None].to(dev)
            lg = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone())
            if isinstance(lg, tuple):
                lg = lg[0]
            tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB).float(),
                                         ids[:, 1:].reshape(-1)))
    model.train()
    model.n_passes = prev
    return tot / n


def model_tile(model):
    return getattr(model, "tile", 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="", help="comma separated arm modules, e.g. mtp,loop,grpo")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--minutes", type=float, default=25.0)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--pc_weight", type=float, default=0.1)
    ap.add_argument("--arm", default="lean", choices=sorted(ARM_OVERRIDES))
    ap.add_argument("--init", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--init_strict", type=int, default=0)
    ap.add_argument("--train_dir", default="/data/ornith-byte/plain/ts-train")
    ap.add_argument("--val_dir", default="/data/ornith-byte/plain/val-ts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    names = [n for n in a.arms.split(",") if n]
    arms = [importlib.import_module("arm_" + n) for n in names]
    tag = "-".join(["base"] + names)
    out = a.out or "/data/ornith-byte/runs/trial_%s.pt" % tag
    if Path(out).exists():
        raise SystemExit("%s exists; refusing to overwrite a checkpoint" % out)

    def emit(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(line + "\n")

    tr = open_ds(a.train_dir, a.seq)
    va = open_ds(a.val_dir, a.seq)
    model, heads, kw = build_model(a)
    init_ok = bool(a.init) and Path(a.init).exists()
    if init_ok:
        load_init(model, a.init, a.init_strict)

    added = 0
    for m in arms:
        added += int(m.build(model) or 0)
    nparam = sum(p.numel() for p in model.parameters())
    pidx = PersistentIndex(table_bits=18, d=a.d, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    ctx = {"pidx": pidx, "accum": a.accum, "rng": rng, "seq": a.seq,
           "vocab": VOCAB, "device": dev, "pc_weight": a.pc_weight, "step": 0}

    base_ce = eval_ce(model, va, a.eval_n, pidx)
    emit({"stage": "init", "arms": tag, "params": nparam, "arm_params": added,
          "d": a.d, "layers": a.layers, "heads": heads, "tile": a.tile,
          "arm": a.arm, "overrides": ARM_OVERRIDES[a.arm], "ctor": kw,
          "init": a.init if init_ok else None, "val_ce_at_init": round(base_ce, 4),
          "train_dir": a.train_dir, "val_dir": a.val_dir, "eval_n": a.eval_n,
          "batch": a.batch, "accum": a.accum, "seq": a.seq, "lr": a.lr,
          "steps_budget": a.steps, "minutes_budget": a.minutes})

    def ckpt_meta(step):
        # ctor kwargs are recorded because a checkpoint without them cannot be
        # rebuilt: an earlier arm omitted `window` and read 12.5 nats on its own
        # training data, which looked like a broken model and was a broken loader.
        return {"model": model.state_dict(), "arch": "Rebar6", "arm": a.arm,
                "d": a.d, "layers": a.layers, "heads": heads, "tile": a.tile,
                "overrides": ARM_OVERRIDES[a.arm], "ctor": kw,
                "arms": names, "steps": step, "n_passes": getattr(model, "n_passes", 1)}

    t0 = time.time()
    deadline = t0 + a.minutes * 60
    best = base_ce
    st = 0
    model.train()
    while st < a.steps and time.time() < deadline:
        for g in opt.param_groups:
            frac = min(1.0, (time.time() - t0) / (a.minutes * 60))
            g["lr"] = a.lr * min(1.0, (st + 1) / 50) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * frac)))
        docs = rng.integers(0, len(tr), a.batch)
        ids = torch.stack([torch.as_tensor(tr[int(i)][0])[: a.seq] for i in docs]).to(dev)
        acc = {}
        for m in arms:
            rec = m.step(model, ids, opt, ctx) or {}
            for k, v in rec.items():
                acc[k] = acc.get(k, 0.0) + float(v)
        st += 1
        ctx["step"] = st
        if st % 50 == 0:
            el = max(time.time() - t0, 1e-9)
            emit({"stage": "train", "step": st, "elapsed_s": round(el),
                  "kb_per_s": round(st * a.batch * a.seq / el / 1000, 1),
                  **{k: round(v / 1, 4) for k, v in acc.items()}})
        if st % a.eval_every == 0:
            ce_v = eval_ce(model, va, a.eval_n, pidx)
            rec = {"stage": "eval", "step": st, "val_ce": round(ce_v, 4),
                   "elapsed_s": round(time.time() - t0)}
            infer = max([getattr(m, "INFER_PASSES", 1) for m in arms] or [1])
            if infer > 1:
                rec["val_ce_at_infer"] = round(eval_ce(model, va, a.eval_n, pidx, passes=infer), 4)
                rec["infer_passes"] = infer
            emit(rec)
            torch.save({**ckpt_meta(st), "val_ce": ce_v}, out.replace(".pt", "_last.pt"))
            if ce_v < best:
                best = ce_v
                torch.save({**ckpt_meta(st), "val_ce": ce_v}, out)

    ce_v = eval_ce(model, va, a.eval_n, pidx)
    emit({"stage": "final", "arms": tag, "step": st, "val_ce": round(ce_v, 4),
          "val_ce_at_init": round(base_ce, 4), "best": round(best, 4),
          "delta": round(ce_v - base_ce, 4), "params": nparam, "arm_params": added,
          "bytes_seen": round(st * a.batch * a.seq / 1e6, 1),
          "elapsed_s": round(time.time() - t0), "out": out})
    torch.save({**ckpt_meta(st), "val_ce": ce_v}, out)


if __name__ == "__main__":
    main()
