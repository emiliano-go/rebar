"""Fine-tune the Rebar 3.08M arm on an absorbing (masked) block-diffusion
objective over general byte text.

    TMPDIR=/data/agent-work/tmp .venv/bin/python train_blockdiff.py --steps 400

Only /data/ornith-byte/corpus/train.bin is trained on; val.bin is held out.
The MASK symbol is one new embedding row (id 260).  Inside the block every
attention layer is bidirectional; the model predicts each target byte at its
own input slot's predicting row (prefix-1+j), with that slot masked, so a
prediction can never read its own answer.
"""
import argparse
import os
import time

import numpy as np
import torch

import common as C

CKPT_DIR = "/data/agent-work/tmp/blockdiffuse-train"


def eval_ce(model, data, prefix, block, rng, n=4, p=None, bidi=True):
    model.eval()
    with torch.no_grad():
        w = C.sample_windows(data, n, prefix, block, rng)
        ids, tgt, msk, _ = C.mask_inputs(w, prefix, block, rng, p=p)
        logits = C.forward(model, ids, bidi=bidi)
        loss, ce = C.diffusion_loss(logits, tgt, msk, prefix, vocab=C.VOCAB)
        rows = logits[:, prefix - 1:prefix - 1 + block, :C.VOCAB]
        acc = float(((rows.argmax(-1) == tgt) & msk).sum()
                    / msk.sum().clamp(min=1))
    model.train()
    return float(loss), float(ce[msk].mean()), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--prefix", type=int, default=16)
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--mask-lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--init", default="",
                    help="checkpoint to warm-start the weights from")
    ap.add_argument("--proxy", action="store_true",
                    help="train the small bidirectional transformer proxy")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    args = ap.parse_args()

    C.set_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(CKPT_DIR, exist_ok=True)

    if args.proxy:
        model = C.build_proxy(d=args.d, layers=args.layers,
                              heads=args.heads,
                              max_len=args.prefix + args.block + 1)
    else:
        model, _ck = C.load_arm()
    mask_row = C.add_mask_row(model)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"], strict=True)
        print("warm start from", args.init, flush=True)
    model.train()
    model.requires_grad_(True)

    base = [p for n, p in model.named_parameters() if n != "emb.weight"]
    opt = torch.optim.AdamW(
        [{"params": base, "lr": args.lr, "weight_decay": 0.01},
         {"params": [mask_row], "lr": args.mask_lr, "weight_decay": 0.0}])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup))

    train = C.load_bytes("train")
    val = C.load_bytes("val")
    history = []
    t_start = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        t0 = time.time()
        opt.zero_grad()
        losses = []
        for _ in range(args.accum):
            w = C.sample_windows(train, args.batch, args.prefix,
                                 args.block, rng)
            ids, tgt, msk, ps = C.mask_inputs(w, args.prefix, args.block, rng)
            logits = C.forward(model, ids, bidi=True)
            loss, ce = C.diffusion_loss(logits, tgt, msk, args.prefix,
                                        vocab=C.VOCAB)
            (loss / args.accum).backward()
            losses.append(float(loss.detach()))
            run += float(loss.detach()) / args.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        dt = time.time() - t0
        if step % args.log_every == 0 or step == 1:
            print("step %4d  loss %.4f  lr %.2e  %.2fs/step  %.1f min"
                  % (step, run / args.log_every, sched.get_last_lr()[0], dt,
                     (time.time() - t_start) / 60), flush=True)
            history.append({"step": step, "train_loss": run / args.log_every,
                            "sec_per_step": dt})
            run = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            v_full = eval_ce(model, val, args.prefix, args.block, rng,
                             n=8, p=1.0)
            v_mix = eval_ce(model, val, args.prefix, args.block, rng, n=8)
            print("  val all-masked CE %.4f acc %.4f | mixed CE %.4f acc %.4f"
                  % (v_full[0], v_full[2], v_mix[0], v_mix[2]), flush=True)
            history.append({"step": step, "val_all_masked_ce": v_full[0],
                            "val_all_masked_acc": v_full[2],
                            "val_mixed_ce": v_mix[0],
                            "val_mixed_acc": v_mix[2]})
        if step % args.save_every == 0 or step == args.steps:
            path = os.path.join(CKPT_DIR, "%s_step%d.pt" % (args.tag, step))
            torch.save({"model": model.state_dict(),
                        "mask_id": C.MASK_ID, "prefix": args.prefix,
                        "block": args.block, "steps": step,
                        "arch": "proxy" if args.proxy else "rebar",
                        "d": args.d, "layers": args.layers,
                        "heads": args.heads,
                        "max_len": args.prefix + args.block + 1,
                        "arm": C.ARM}, path)
            print("  saved", path, flush=True)
    C.save_json(os.path.join(CKPT_DIR, "%s_history.json" % args.tag), history)
    print("done %.1f min" % ((time.time() - t_start) / 60))


if __name__ == "__main__":
    main()
