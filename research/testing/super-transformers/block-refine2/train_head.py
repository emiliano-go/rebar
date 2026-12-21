"""Train the BlockRefine head on the frozen 3.08M arm.

    TMPDIR=/data/agent-work/tmp <repo>/.venv/bin/python train_head.py [--steps N]

The arm never updates. For each 16-byte block the head reads the arm's
bidirectional logits at a row whose answer slot is still masked, and is
trained with the arm's own teacher-forced AR distribution as the target
(self-distillation inside the block) plus a confidence head against the AR
probability of the byte it picks.

Train text only: the four held-out text files are never touched here.
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import (BLOCK, FILL, PREFIX, RESULTS, RefineHead, forward_block,  # noqa: E402
                    head_features, load_model, sample_windows, split_files)

torch.set_num_threads(1)


def build_pool(model, n, seed, path):
    """Windows plus the frozen arm's AR target distribution for their block."""
    if os.path.exists(path):
        d = torch.load(path, weights_only=True)
        if d["n"] == n:
            return d["windows"], d["target"]
    windows = sample_windows(split_files()[0], n, seed)
    target = []
    t0 = time.perf_counter()
    for i in range(0, n, 8):
        ids = windows[i:i + 8]
        lg = forward_block(model, ids[:, :PREFIX + BLOCK], PREFIX, BLOCK,
                           bidi=False)
        target.append(F.softmax(lg.float(), dim=-1))
    target = torch.cat(target)
    torch.save({"windows": windows, "target": target, "n": n}, path)
    print(f"pool: {n} windows, targets in {time.perf_counter() - t0:.1f}s",
          flush=True)
    return windows, target


def corrupt(windows, rng):
    """(n, B) guesses with row 0 known and the rest masked i.i.d."""
    block = windows[:, PREFIX:PREFIX + BLOCK].clone()
    n, B = block.shape
    u = torch.tensor([rng.random() for _ in range(n)])
    keep = torch.rand(n, B) < u[:, None]
    keep[:, 0] = True
    guess = torch.where(keep, block, torch.full_like(block, FILL))
    return guess, block


@torch.no_grad()
def scheduled_sample(model, head, windows, guess, p, rng):
    """Replace some masked inputs with the head's own predictions.

    One no-grad block forward scores the rows inference would read; each such
    row j may write its prediction into input j+1 (the inference commit rule)
    with probability p.  Rows whose answer slot is no longer fill are then not
    read in the training forward, so the answer-never-visible rule still holds.
    """
    ids = torch.cat([windows[:, :PREFIX], guess], dim=1)
    lg = forward_block(model, ids, PREFIX, BLOCK, bidi=True)
    known = guess != FILL
    known[:, 0] = True
    rows = torch.zeros_like(guess, dtype=torch.bool)
    rows[:, -1] = True
    rows[:, :-1] = ~known[:, 1:]
    out = guess.clone()
    for i in range(guess.shape[0]):
        ri = rows[i].nonzero().squeeze(1).tolist()
        if not ri:
            continue
        feats = head_features(known[i], ri, lg[i, ri], BLOCK)
        refined, _conf = head(lg[i, ri], feats)
        for j, pred in zip(ri, refined.argmax(-1).tolist()):
            if j + 1 < BLOCK and not bool(known[i, j + 1]) and rng.random() < p:
                out[i, j + 1] = pred
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pool", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sched-sample", type=float, default=0.0,
                    help="max probability of feeding a masked input the head's "
                         "own prediction (0 = plain teacher forcing)")
    ap.add_argument("--ss-ramp", type=int, default=0,
                    help="steps over which the scheduled-sampling probability "
                         "ramps to its max (0 = half the run)")
    ap.add_argument("--ss-every", type=int, default=1,
                    help="apply scheduled sampling every k steps")
    ap.add_argument("--out", default=os.path.join(RESULTS, "head.pt"))
    ap.add_argument("--log", default=os.path.join(RESULTS, "train_log.json"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(RESULTS, exist_ok=True)
    model = load_model()
    windows, target = build_pool(model, args.pool, args.seed,
                                 os.path.join(RESULTS, "pool.pt"))
    head = RefineHead(vocab=model.emb.weight.shape[0])
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    ss_ramp = args.ss_ramp or max(1, args.steps // 2)
    log, t0 = [], time.perf_counter()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(windows), (args.batch,))
        guess, block = corrupt(windows[idx], rng)
        p_ss = (args.sched_sample * min(1.0, step / ss_ramp)
                if args.sched_sample > 0 else 0.0)
        if p_ss > 0 and step % args.ss_every == 0:
            guess = scheduled_sample(model, head, windows[idx], guess, p_ss,
                                     rng)
        tgt = target[idx]
        ids = torch.cat([windows[idx, :PREFIX], guess], dim=1)
        lg = forward_block(model, ids, PREFIX, BLOCK, bidi=True)
        known = guess != FILL
        known[:, 0] = True
        rows = torch.zeros_like(guess, dtype=torch.bool)
        rows[:, -1] = True
        rows[:, :-1] = ~known[:, 1:]
        ref_rows, tg_rows = [], []
        for i in range(args.batch):
            ri = rows[i].nonzero().squeeze(1).tolist()
            feats = head_features(known[i], ri, lg[i, ri], BLOCK)
            refined, conf = head(lg[i, ri], feats)
            ref_rows.append((refined, conf))
            tg_rows.append(tgt[i, ri])
        refined = torch.cat([r for r, _c in ref_rows])
        conf = torch.cat([c for _r, c in ref_rows])
        tgt_rows = torch.cat(tg_rows)
        logp = F.log_softmax(refined, dim=-1)
        loss_d = -(tgt_rows * logp).sum(-1).mean()
        pred = refined.argmax(-1)
        tconf = tgt_rows.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        loss_c = F.binary_cross_entropy_with_logits(conf, tconf)
        loss = loss_d + 0.5 * loss_c
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                true_rows = torch.cat([block[i, rows[i]] for i in range(args.batch)])
                acc = (pred == true_rows).float().mean().item()
                ar_acc = (tgt_rows.argmax(-1) == true_rows).float().mean().item()
            rec = {"step": step, "loss": float(loss), "distill": float(loss_d),
                   "conf": float(loss_c), "head_acc": acc, "ar_acc": ar_acc,
                   "p_ss": round(p_ss, 3),
                   "sec": round(time.perf_counter() - t0, 1)}
            log.append(rec)
            print(json.dumps(rec), flush=True)
    torch.save({"state": head.state_dict(), "steps": args.steps,
                "batch": args.batch, "pool": args.pool, "lr": args.lr,
                "seed": args.seed, "sched_sample": args.sched_sample,
                "ss_ramp": ss_ramp, "ss_every": args.ss_every}, args.out)
    json.dump(log, open(args.log, "w"), indent=1)
    print("wrote", args.out, "and", args.log)


if __name__ == "__main__":
    main()
