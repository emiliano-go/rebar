"""Conditional horizon: can the loop tell when to stop? (arXiv:2611.24001)

The proximal arm (xprox.py, run t4_p3c) made every pass emit a complete
answer: pass p gives the node after min(p+1, k) hops. That makes a halt
decision well posed -- pass p should stop exactly when p+1 == k -- and it
makes the halt free to supervise, because k is already in the generator's
metadata and an early halt costs accuracy automatically, since that pass's
answer is the wrong node.

Two ways to read the signal off the same weights:

  head  a 257-parameter linear probe on the pass hidden state at the answer
        position, trained with BCE against the target "p + 1 == k".
  conf  no parameters at all: stop at the first pass whose answer head is
        confident, meaning min over the two answer positions of the top-1
        softmax probability exceeds a threshold.

Measured: exact-match read at the halted pass, and the mean number of passes
used. A perfect halt on this task uses mean k = 2.0 passes, where the fixed
3-pass arm uses 3.0. The fixed-pass accuracy is reported alongside so the
comparison is at equal accuracy, not equal weights.

What this arm can and cannot show: halting at inference saves inference
compute only. Training still runs all P passes to have a target at every
pass, so this arm does not by itself recover the per-FLOP training gap; that
would need sampled horizons, which is a separate arm.
"""

import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from xtrace import DEV, PAD, answer_loss, gen_one  # noqa: E402
from xprox import (build_prox, gen_batch_prox, go_node, prox_loss,  # noqa: E402
                   run_forward)


def halt_targets(ks, passes):
    """y[p] = 1 iff pass p has reached the k-hop node, i.e. p + 1 >= k."""
    ar = torch.arange(passes, device=DEV).unsqueeze(1)
    return (ar + 1 >= ks.unsqueeze(0)).float()


def batch_for_eval(k, n, n_edges, seq, passes, tail):
    """One fixed-k eval batch with the per-pass position and target maps."""
    rng = np.random.default_rng(999)
    ids = torch.full((n, seq), PAD, dtype=torch.long)
    apos = torch.zeros(n, dtype=torch.long)
    pos = torch.zeros(passes, n, dtype=torch.long)
    tgt = torch.zeros(passes, n, dtype=torch.long)
    for b in range(n):
        txt, ap, sp, stg, _m = gen_one(k, n_edges, rng, tail=tail)
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, : len(t)] = t
        apos[b] = ap
        ch = [go_node(txt)] + list(stg)
        for p in range(passes):
            pos[p, b] = sp[min(p, k - 1)]
            tgt[p, b] = ch[min(p + 1, k)]
    return ids.to(DEV), apos.to(DEV), pos.to(DEV), tgt.to(DEV)


def first_hit(mask):
    """Index of the first True per row, else last index. mask: (P, n) bool."""
    p, n = mask.shape
    idx = torch.full((n,), p - 1, dtype=torch.long, device=mask.device)
    for j in range(p - 1, -1, -1):
        idx = torch.where(mask[j], torch.full_like(idx, j), idx)
    return idx


@torch.no_grad()
def eval_horizon(model, head, halt, captured, kmax, n_edges, seq, n_per_k, passes,
                 tail, thresholds):
    """Per-k accuracy at the halted pass, and how many passes each rule spent.

    The answer at pass p is read from the tied output head applied to that
    pass's hidden state -- the node head (lg_list) is only the auxiliary
    64-way probe, so comparing it against symbol ids is meaningless.
    """
    model.eval()
    out = {"fixed": {}, "head": {}, "passes": {}, "conf": {},
           "halt_p": {}, "acc_at_pass": {}, "halt_correct": {}, "node_acc": {}}
    for k in range(1, kmax + 1):
        ids, apos, pos, tgt = batch_for_eval(k, n_per_k, n_edges, seq, passes, tail)
        _lg, lg_list = run_forward(model, head, captured, ids)
        hs = captured["passes"]
        ar = torch.arange(n_per_k, device=DEV)
        pred = torch.stack([apos - 1, apos])                  # (2, n) positions
        want_ids = torch.stack([ids[ar, apos], ids[ar, apos + 1]])  # (2, n)
        ok, conf = [], []
        for p in range(passes):
            lgp = F.linear(model.norm(hs[p][ar.unsqueeze(0), pred]), model.emb.weight)
            ok.append((lgp.argmax(-1) == want_ids).all(0))
            conf.append(lgp.softmax(-1).max(-1).values.min(0).values)
        ok, conf = torch.stack(ok), torch.stack(conf)
        hp = torch.sigmoid(torch.stack([halt(hs[p][ar, pos[p]]).squeeze(-1)
                                        for p in range(passes)]))
        want = torch.full((n_per_k,), min(k, passes) - 1, dtype=torch.long, device=DEV)
        out["fixed"][k] = float(ok[-1].float().mean())
        out["acc_at_pass"][k] = [float(ok[p].float().mean()) for p in range(passes)]
        out["node_acc"][k] = [float((lg_list[p][ar, pos[p]].argmax(-1) == tgt[p]).float().mean())
                              for p in range(passes)]
        out["halt_p"][k] = [round(float(hp[p].mean()), 4) for p in range(passes)]
        ih = first_hit(hp > 0.5)
        out["head"][k] = float(ok[ih, ar].float().mean())
        out["passes"][k] = [round(float((ih + 1).float().mean()), 3),
                            round(float((want + 1).float().mean()), 3)]
        out["halt_correct"][k] = float((ih == want).float().mean())
        for t in thresholds:
            ic = first_hit(conf >= t)
            out["conf"].setdefault(str(t), {})[k] = [float(ok[ic, ar].float().mean()),
                                                     round(float((ic + 1).float().mean()), 3)]
    model.train()
    return out


def mean_of(d):
    return round(float(np.mean(list(d.values()))), 4) if d else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kmax", type=int, default=3)
    ap.add_argument("--nedges", type=int, default=4)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--proxmode", choices=["cur", "self", "none"], default="cur")
    ap.add_argument("--prox_weight", type=float, default=1.0)
    ap.add_argument("--halt_weight", type=float, default=1.0)
    ap.add_argument("--ans_pass", type=float, default=0.0,
                    help="weight on per-pass answer CE through the tied output head")
    ap.add_argument("--halt_pen", type=float, default=0.0,
                    help="weight on the mean halt probability at passes before the answer")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--conf", type=float, nargs="*", default=[0.5, 0.9])
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--out")
    ap.add_argument("--log")
    ap.add_argument("--tail", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model, head, captured = build_prox(a.seq, a.passes)
    halt = torch.nn.Linear(256, 1).to(DEV)
    torch.nn.init.zeros_(halt.weight)
    torch.nn.init.zeros_(halt.bias)
    params = list(model.parameters()) + list(head.parameters()) + list(halt.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    cfg = {"passes": a.passes, "proxmode": a.proxmode, "halt_weight": a.halt_weight,
           "halt_pen": a.halt_pen, "kmax": a.kmax, "nedges": a.nedges, "tail": a.tail,
           "steps": a.steps, "batch": a.batch, "params": sum(p.numel() for p in params)}
    print(json.dumps({"stage": "init", **cfg}), flush=True)
    logf = open(a.log, "a") if a.log else None
    if logf:
        logf.write(json.dumps({"stage": "init", **cfg}) + "\n")
        logf.flush()

    def emit(rec):
        print(json.dumps(rec), flush=True)
        if logf:
            logf.write(json.dumps(rec) + "\n")
            logf.flush()

    t0 = time.time()
    for step in range(1, a.steps + 1):
        ids, mask, pos, tgt, succ, ks = gen_batch_prox(a.batch, a.kmax, a.nedges, rng,
                                                      a.seq, a.passes, a.tail)
        ids, mask = ids.to(DEV), mask.to(DEV)
        pos, tgt, succ, ks = pos.to(DEV), tgt.to(DEV), succ.to(DEV), ks.to(DEV)
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lg, lg_list = run_forward(model, head, captured, ids)
        loss = answer_loss(lg, ids, mask)
        pl, ag = prox_loss(lg_list, pos, tgt, succ, a.proxmode)
        hs = captured["passes"]
        ar = torch.arange(a.batch, device=DEV)
        if a.ans_pass > 0:
            # Per-pass answer supervision through the tied output head, with the
            # same proximal target the node head gets: pass p must emit the node
            # after min(p+1, k) hops. Without this, halting at pass p < P reads a
            # hidden state whose answer readout was never trained (see report 59).
            base = mask.float().argmax(-1)
            predpos = torch.stack([base, base + 1], dim=1)
            wantb = torch.stack([97 + tgt // 8, 97 + tgt % 8], dim=2)
            apl = 0.0
            for p in range(a.passes):
                lgp = F.linear(model.norm(hs[p][ar.unsqueeze(1), predpos]), model.emb.weight)
                apl = apl + F.cross_entropy(lgp.reshape(-1, lgp.shape[-1]), wantb[p].reshape(-1))
            loss = loss + a.ans_pass * apl / a.passes
        y = halt_targets(ks, a.passes)
        lp = torch.stack([halt(hs[p][ar, pos[p]]).squeeze(-1) for p in range(a.passes)])
        hl = F.binary_cross_entropy_with_logits(lp, y)
        pen = ((torch.sigmoid(lp) * (1.0 - y)).sum() / (1.0 - y).sum().clamp_min(1.0)) if a.halt_pen else 0.0
        loss = loss + a.prox_weight * pl + a.halt_weight * hl + a.halt_pen * pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 100 == 0:
            emit({"stage": "train", "step": step, "loss": round(float(loss), 4),
                  "prox": round(float(pl), 4), "halt": round(float(hl), 4),
                  "lr": lr, "elapsed_s": round(time.time() - t0, 1)})
        if step % a.eval_every == 0:
            r = eval_horizon(model, head, halt, captured, a.kmax, a.nedges, a.seq,
                            a.eval_n, a.passes, a.tail, a.conf)
            emit({"stage": "eval", "step": step, **{kk: r[kk] for kk in
                  ("fixed", "head", "passes", "halt_correct", "halt_p", "acc_at_pass")},
                  "conf": r["conf"], "mean_fixed": mean_of(r["fixed"]),
                  "mean_head": mean_of(r["head"]),
                  "mean_passes": round(float(np.mean([v[0] for v in r["passes"].values()])), 3),
                  "mean_oracle_passes": round(float(np.mean([v[1] for v in r["passes"].values()])), 3)})
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    r = eval_horizon(model, head, halt, captured, a.kmax, a.nedges, a.seq, a.eval_n * 2,
                     a.passes, a.tail, a.conf)
    emit({"stage": "final", **cfg, **r, "mean_fixed": mean_of(r["fixed"]), "mean_head": mean_of(r["head"]),
          "mean_passes": round(float(np.mean([v[0] for v in r["passes"].values()])), 3),
          "mean_oracle_passes": round(float(np.mean([v[1] for v in r["passes"].values()])), 3),
          "elapsed_s": round(time.time() - t0, 1)})
    if a.out:
        torch.save({"model": model.state_dict(), "head": head.state_dict(),
                    "halt": halt.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "acc": r["fixed"], **cfg}, a.out)
        print("WROTE", a.out, flush=True)
    if logf:
        logf.close()


if __name__ == "__main__":
    main()
