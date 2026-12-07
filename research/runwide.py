"""Width-parameterised training run on the fixed loop.

runv6 hardcodes d=128 and the default tile=64, which issues sixteen kernel
launches per 1024-byte document and leaves the GPU idle: measured 11.3 KB/s
against 49.3 KB/s for the same math at tile=1024 (logits agree to 5.3e-05).
The band mask anchors rows to TILE=64 and the index store keeps one summary
per TILE, so the wider query block is a scheduling choice, not a different
model.

Gradient accumulation raises the effective batch without raising activation
memory, which is the binding constraint: 16x1024 already overflows 8 GB.

Nine hours at d=192 is ~0.98 GB of bytes, 142 bytes/parameter, near the
compute-optimal ratio for English. At d=128 the same nine hours are 516
bytes/parameter, data-rich and capacity-bound, so the wider model is the
better use of a fixed clock (bench_train_rate.py).
"""
import argparse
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
from v2 import SharedPool  # noqa: E402
from v5 import GATE_MAX  # noqa: E402
from runv4 import ARMS, plant_random_repeats  # noqa: E402

# bench_arms.py prices each organ in seconds per step at d=256: the shared
# pool alone is 0.82 of 1.45 s (57%), where it is a 3.1M-parameter dense
# expert stack evaluated once per layer. "lean" drops the organ set and
# trains 2.4x more bytes in the same clock; "smallmoe" keeps routing but
# pays a quarter of the expert compute. Which of the three is better per
# second is a measurement, not a preference.
ARM_OVERRIDES = {
    "full": {},
    "lean": dict(levels=0, use_index=False, exact_every=0, zp=False, moe=False),
    "smallmoe": dict(levels=0, use_index=False, exact_every=0, zp=False),
}

dev = "cuda"

# Top-level parameter names that belong to an organ rather than to the base
# stack. The gates are in this list too: the optimizer needs one group per
# rate, and freezing the organ behind a gate is a different knob from freezing
# the gate itself, so the code below spells out which one it means.
ORGAN_PREFIXES = ("pool", "slow", "idx_proj", "idx_gate", "zp_w", "gates")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--window", type=int, default=0,
                    help="attention reach in keys; 0 keeps the constructor default")
    ap.add_argument("--seq", type=int, default=1024,
                    help="bytes per training sample. A sample only exercises "
                         "the cross-tile organs (bank, slow read vector, zp "
                         "mixture) when it spans more than one tile; with "
                         "seq == tile their state is written and never read.")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--base_lr_scale", type=float, default=0.2,
                    help="base parameters train at --lr times this. 1.0 is one "
                         "flat rate for everything, which the original "
                         "base-control recipe does not use.")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--steps", type=int, default=10 ** 9)
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--pc_weight", type=float, default=0.1)
    ap.add_argument("--open_gates", type=int, default=1,
                    help="open OrganGates at construction. Rebar5 registers each "
                         "organ gate at 0, so the organ contributes nothing "
                         "until something calls open_(); without this the organ "
                         "compute is paid and its output is not.")
    ap.add_argument("--pin_gates", type=float, default=-1.0,
                    help="hold every organ gate at this value and freeze it. "
                         "A gate at 0 multiplies the organ output by zero, and "
                         "dL/dW_organ is then exactly zero too, so the organ "
                         "weights cannot leave their initialisation however "
                         "long the run lasts. Pinning a small positive value "
                         "gives the organ weights a gradient while keeping the "
                         "gate out of the comparison, which is what separates "
                         "'the organs are harmful' from 'the organs never got "
                         "a chance to train'.")
    ap.add_argument("--gate_init", type=float, default=-1.0,
                    help="write every organ gate to this value before the first "
                         "step and leave it trainable. --open_gates opens to "
                         "alpha_open (=1.0); this writes any value, which is "
                         "what the census lineage needed: its gates sit at "
                         "2.732363-2.787680 and were never trained. Organ "
                         "output is a signed residual, so values above 1 are "
                         "meaningful; set_value clamps at GATE_MAX, and this "
                         "flag refuses rather than let a clamp pass silently.")
    ap.add_argument("--freeze_organs", type=int, default=0,
                    help="hold every organ weight at its construction draw "
                         "while the base keeps training. With --gate_init and "
                         "--pin_gates this is the control arm for the deciding "
                         "comparison: same open gate, same draw, no organ "
                         "gradient, so any gap between it and the trained arm "
                         "is the organ weights' learning and not the extra "
                         "residual path.")
    ap.add_argument("--eval_n", type=int, default=8,
                    help="val windows per eval. Eight of 544 windows is 1.5%% of "
                         "the val set and scored about 0.5 nats better than 64.")
    ap.add_argument("--distill", type=float, default=0.0)
    ap.add_argument("--repeat_frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="checkpoint to start from")
    ap.add_argument("--init_strict", type=int, default=1,
                    help="load --init with strict key matching. A lean "
                         "checkpoint has no organ parameters, so starting the "
                         "full arm from one needs 0: the organ weights keep "
                         "their construction-time values instead of the load "
                         "failing.")
    ap.add_argument("--arm", default="full", choices=sorted(ARM_OVERRIDES))
    ap.add_argument("--train_dir", default="/data/ornith-byte/targets/train-full")
    ap.add_argument("--val_dir", default="/data/ornith-byte/targets/val-full")
    ap.add_argument("--out", default="/data/ornith-byte/rebar9_d192.pt")
    ap.add_argument("--log", default=None)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.distill > 0.0 and a.repeat_frac > 0.0:
        # plant_random_repeats rewrites the bytes, and the stored teacher
        # distribution describes the bytes that were there before. Mixing the
        # two scores planted spans against targets for text that is no longer
        # in the document, so the soft loss would be quietly wrong.
        raise SystemExit("--distill needs --repeat_frac 0.0: planted repeats "
                         "invalidate the stored teacher targets")

    def open_ds(path):
        # A shard tree announces its own format: the teacher-target shards
        # carry targets.f16, plain prose shards cannot afford 520 bytes per
        # position and store symbols only.
        fmt = json.loads((Path(path) / "manifest.json").read_text()).get("format", "")
        cls = PlainDataset if fmt == "plain-symbols-v1" else TargetDataset
        return cls(path, seq_len=a.seq)

    tr = open_ds(a.train_dir)
    va = open_ds(a.val_dir)
    if a.distill > 0.0 and isinstance(tr, PlainDataset):
        raise SystemExit("--distill needs teacher targets; %s is plain symbols"
                         % a.train_dir)

    heads = max(1, a.d // 32)
    arm = dict(ARMS["full"])
    arm.update(ARM_OVERRIDES[a.arm])
    arm_kw = dict(arm)
    if a.window:
        arm_kw["window"] = a.window
    model = Rebar6(d=a.d, layers=a.layers, heads=heads, tile=a.tile,
                  **arm_kw).to(dev)
    if a.arm == "smallmoe":
        # keep the routed-expert path, pay a quarter of its arithmetic: two
        # experts with a 2d hidden instead of four with 4d.
        model.pool = SharedPool(a.d, a.layers, experts=2, hidden=2 * a.d).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    if a.init:
        # A second stage starts from the first stage's weights but its own
        # optimiser state: the point is a new corpus distribution, not a
        # resumption of the same stream.
        prev = torch.load(a.init, map_location=dev, weights_only=False)
        model.load_state_dict(prev["model"], strict=bool(a.init_strict))
        print("initialised from %s (steps %s val_ce %s)"
              % (a.init, prev.get("steps"), prev.get("val_ce")), flush=True)
    if a.open_gates and hasattr(model, "gates") and model.gates.names:
        # Strictly after the init load: a checkpoint that carries gates would
        # otherwise overwrite the opened values and this flag would be silently
        # ignored, leaving the run at whatever the checkpoint recorded.
        for name in model.gates.names:
            model.gates.open_(name)
    if a.pin_gates >= 0.0 and hasattr(model, "gates") and model.gates.names:
        # After open_gates on purpose: pinning wins over opening, so a command
        # that passes both means "hold this value", not "open, then hold".
        for name in model.gates.names:
            model.gates.set_value(name, a.pin_gates)
            model.gates.get_parameter(name).requires_grad_(False)
    if a.gate_init >= 0.0 and hasattr(model, "gates") and model.gates.names:
        # Construct-open, which is not the same as ramping open: the value is in
        # place before the first step, so the organ is inside the graph from
        # step 1 instead of receiving gradient only after a schedule arrives.
        # set_value clamps to GATE_MAX, so a value above it lands at 1.0 and the
        # log would report an arm that was never run; refuse instead.
        for name in model.gates.names:
            model.gates.open_(name, a.gate_init)
            got = model.gates.scalar(name)
            if abs(got - a.gate_init) > 1e-6:
                raise SystemExit("--gate_init %g became %g for gate %r: "
                                 "set_value clamps to GATE_MAX=%g"
                                 % (a.gate_init, got, name, GATE_MAX))
    gate_values = model.gates.values() if hasattr(model, "gates") else {}
    pidx = PersistentIndex(table_bits=18, d=a.d, device=dev)
    # Three groups, because the recipe runs them at different rates and one
    # flat rate measures damage instead of organs: a trained base moved at the
    # organ rate loses half again its validation CE in a hundred steps, so both
    # arms of an organs-vs-none comparison would be falling and the difference
    # between them would say nothing.  runv5.phase2 uses 0.2 for this ratio.
    if a.freeze_organs:
        # The control arm for the deciding comparison. Everything is the same
        # as the trained arm -- same seed, same construction draw, same open
        # gate -- except that no organ weight can move, so the gap between the
        # two arms is the organ weights' gradient and not the extra residual
        # path a nonzero gate adds. Gates are excluded here on purpose:
        # --pin_gates is the knob for holding those, and freezing them from
        # this flag would make the two controls silent aliases.
        for name, p in model.named_parameters():
            top = name.split(".")[0]
            if top in ORGAN_PREFIXES and top != "gates":
                p.requires_grad_(False)
    base_p, organ_p, gate_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.split(".")[0] == "gates":
            gate_p.append(p)
        elif name.split(".")[0] in ORGAN_PREFIXES:
            organ_p.append(p)
        else:
            base_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": base_p, "lr": a.lr * a.base_lr_scale},
         {"params": organ_p, "lr": a.lr},
         {"params": gate_p, "lr": a.lr}], weight_decay=0.01)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]

    def ckpt_meta(step):
        # Enough to rebuild the exact model: the arm name alone is not, since
        # smallmoe swaps the pool after construction.
        return {"model": model.state_dict(), "arch": "Rebar6", "arm": a.arm,
                "d": a.d, "layers": a.layers, "heads": heads, "tile": a.tile,
                "overrides": ARM_OVERRIDES[a.arm],
                "smallmoe": a.arm == "smallmoe", "steps": step}

    def emit(rec):
        line = json.dumps(rec)
        print(line, flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(line + "\n")

    emit({"stage": "init", "d": a.d, "heads": heads, "layers": a.layers,
          "params": nparam, "tile": a.tile, "batch": a.batch, "accum": a.accum,
          "arm": a.arm, "overrides": ARM_OVERRIDES[a.arm],
          "effective_bytes_per_step": a.batch * a.seq * a.accum,
          "lr": a.lr, "base_lr_scale": a.base_lr_scale, "steps_budget": a.steps, "minutes_budget": a.minutes,
          "gate_values": gate_values, "eval_n": a.eval_n,
          "gate_init": a.gate_init, "freeze_organs": a.freeze_organs})

    def eval_ce(n=None):
        n = a.eval_n if n is None else n

        model.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(n):
                ids = torch.as_tensor(va[i % len(va)][0])[None].to(dev)
                lg = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx.clone())
                if isinstance(lg, tuple):
                    lg = lg[0]
                tot += float(F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                             ids[:, 1:].reshape(-1)))
        model.train()
        return tot / n

    t0 = time.time()
    deadline = t0 + a.minutes * 60
    best = float("inf")
    st = 0
    model.train()
    while st < a.steps and time.time() < deadline:
        for g in opt.param_groups:
            lr = g["base_lr"] * min(1.0, (st + 1) / a.warmup)
            frac = min(1.0, (time.time() - t0) / (a.minutes * 60))
            g["lr"] = lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        opt.zero_grad(set_to_none=True)
        ce_acc = 0.0
        soft_acc = 0.0
        for _ in range(a.accum):
            docs = rng.integers(0, len(tr), a.batch)
            items = [tr[int(i)] for i in docs]
            ids = torch.stack([torch.as_tensor(it[0])[:a.seq] for it in items])
            soft = None
            if a.distill > 0.0:
                # targets[t] is the teacher's distribution for the byte at t+1,
                # which is exactly what the logit at position t is asked for.
                soft = torch.from_numpy(
                    np.stack([np.asarray(it[1], dtype=np.float32)[:a.seq] for it in items])
                ).to(dev)
            ids = plant_random_repeats(ids, rng, a.repeat_frac).to(dev)
            ids_cpu = ids.cpu()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, ids_cpu=ids_cpu, persistent_index=pidx)
                lg, bank_reads = out if isinstance(out, tuple) else (out, [])
                ce = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                     ids[:, 1:].reshape(-1))
                train_term = ce
                if soft is not None:
                    logp = F.log_softmax(lg[:, :-1].float(), dim=-1)
                    soft_ce = -(soft[:, :-1] * logp).sum(-1).mean()
                    train_term = (1.0 - a.distill) * ce + a.distill * soft_ce
                    soft_acc += float(soft_ce.detach())
                loss = train_term / a.accum
                if bank_reads:
                    try:
                        loss = loss + a.pc_weight * model.predictive_coding_loss(bank_reads) / a.accum
                    except Exception:
                        pass
            loss.backward()
            ce_acc += float(ce.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        st += 1
        if st % 50 == 0:
            el = time.time() - t0
            rec = {"stage": "train", "step": st, "ce": round(ce_acc / a.accum, 4),
                   "elapsed_s": round(el), "kb_per_s": round(st * a.batch * a.seq * a.accum / el / 1000, 1),
                   "mb_seen": round(st * a.batch * a.seq * a.accum / 1e6, 1)}
            if a.distill > 0.0:
                rec["soft_ce"] = round(soft_acc / a.accum, 4)
            emit(rec)
        if st % a.eval_every == 0:
            ce_v = eval_ce()
            emit({"stage": "eval", "step": st, "val_ce": round(ce_v, 4),
                  "elapsed_s": round(time.time() - t0)})
            if ce_v < best:
                best = ce_v
                torch.save({**ckpt_meta(st), "val_ce": ce_v}, a.out)
            torch.save({**ckpt_meta(st), "val_ce": ce_v}, a.out.replace(".pt", "_last.pt"))
    ce_v = eval_ce()
    # A gate still at exactly its opened value never moved, so its organ is a
    # constant however "open" the log says it is: organinit_full finished with
    # bank 1.000000 and zp 1.000000 after 1649 steps and nothing reported it.
    never_moved = [n for n, v in (model.gates.values() if hasattr(model, "gates")
                                  else {}).items() if v == 1.0]
    emit({"stage": "final", "step": st, "val_ce": round(ce_v, 4),
          "best": round(best, 4), "elapsed_s": round(time.time() - t0),
          "mb_seen": round(st * a.batch * a.seq * a.accum / 1e6, 1),
          "gates_never_moved": never_moved or None,
          "bytes_per_param": round(st * a.batch * a.seq * a.accum / nparam)})
    torch.save({**ckpt_meta(st), "val_ce": ce_v}, a.out)


if __name__ == "__main__":
    main()
