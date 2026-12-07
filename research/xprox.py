"""Proximal-target loop on the k-hop trace task (arXiv:2611.22737).

Why this exists: the loop arm on TinyStories converged to the exact identity
(loop_gain 0.0002, improved_frac 0.21). The paper says a loop with a standard
target has a loss floor no capacity removes, while *proximal* targets -- one
where a correct answer is a fixed point -- make each pass only have to beat its
own input. That arm was never run, because the old loop had only a halt-head BCE
and no per-pass target.

Mechanism: the block stack is applied P times to the same window (model.n_passes,
already in v6.forward). A node head reads the deepest hidden state at each pass
and is trained so that pass p emits the node reached after p+1 hops. A correct
chain is therefore a fixed point (once at the k-hop node, every later pass
targets the same node), while an identity pass is penalised wherever the
successor is not the node itself.

Modes for the per-pass target:
  cur   target = ground-truth node after min(p+1, k) hops  (bootstrap-safe;
        a converged chain is still a fixed point)
  self  target = successor(argmax of the previous pass), falling back to the
        ground truth only when the predicted node has no successor. This is the
        paper's fully proximal form: the target is derived from the model's own
        state, not from the label.
  none  no per-pass loss (the extra-compute control: same P, plain answer CE)

Metric for the falsifier: final answer exact-match per k, plus pass_agree --
the fraction of positions where pass p's argmax equals pass (p-1)'s. A value
near 1.0 means the loop collapsed to identity again, whatever the CE says.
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
from xtrace import (DEV, NNODE, PAD, VOCAB, answer_loss, build,  # noqa: E402
                    forward, gen_one)


def go_node(txt):
    """First chain node, read from the 'GO xx' line the model itself sees."""
    i = txt.index(b"GO ") + 3
    return (txt[i] - 97) * 8 + (txt[i + 1] - 97)


def gen_batch_prox(bs, kmax, n_edges, rng, seq, passes, tail=False):
    """Batch plus, per sample, the pass->position and pass->target maps.

    Target for pass p is the node reached after min(p+1, k) hops, so once the
    chain is exhausted the target stops moving: a correct answer is a fixed
    point, and a pass that repeats its input is wrong wherever the successor
    differs from the node.
    """
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    pos = torch.zeros(passes, bs, dtype=torch.long)
    tgt = torch.zeros(passes, bs, dtype=torch.long)
    succ = torch.full((bs, NNODE), -1, dtype=torch.long)
    ks = torch.zeros(bs, dtype=torch.long)
    for b in range(bs):
        k = int(rng.integers(1, kmax + 1))
        txt, apos, spos, stg, _meta = gen_one(k, n_edges, rng, tail=tail)
        assert len(txt) <= seq, f"example {len(txt)} > seq {seq}"
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, : len(t)] = t
        mask[b, apos - 1] = True
        mask[b, apos] = True
        ch = [go_node(txt)] + list(stg)
        for p in range(passes):
            pos[p, b] = spos[min(p, k - 1)]
            tgt[p, b] = ch[min(p + 1, k)]
        for i in range(k):
            succ[b, ch[i]] = ch[i + 1]
        ks[b] = k
    return ids, mask, pos, tgt, succ, ks


def build_prox(seq, passes, d=256, layers=8):
    model, _, _ = build(1, 1, False, d=d, layers=layers, seq=seq)
    model.n_passes = passes
    captured = {"passes": []}

    def hook(_m, _i, out):
        captured["passes"].append(out[0] if isinstance(out, tuple) else out)

    model.blocks[-1].register_forward_hook(hook)
    head = torch.nn.Linear(d, NNODE).to(DEV)
    return model, head, captured


def run_forward(model, head, captured, ids):
    captured["passes"] = []
    lg = forward(model, ids)
    hs = captured["passes"]
    if len(hs) != model.n_passes:
        raise RuntimeError(f"captured {len(hs)} passes, expected {model.n_passes}")
    return lg, [head(h) for h in hs]


def prox_loss(lg_list, pos, tgt, succ, mode):
    b = pos.shape[1]
    ar = torch.arange(b, device=DEV)
    total, agree, n_agree = 0.0, 0.0, 0
    prev_pred = None
    for p, lg in enumerate(lg_list):
        cur = lg[ar, pos[p]]
        want = tgt[p]
        if mode == "self" and prev_pred is not None:
            ns = succ[ar, prev_pred]
            want = torch.where(ns >= 0, ns, want)
        total = total + F.cross_entropy(cur, want)
        if prev_pred is not None:
            agree += float((cur.argmax(-1) == prev_pred).float().mean())
            n_agree += 1
        prev_pred = cur.argmax(-1).detach()
    return total / len(lg_list), (agree / n_agree if n_agree else 0.0)


@torch.no_grad()
def eval_passes(model, head, captured, kmax, n_edges, seq, n_per_k, passes, tail=False):
    """Final answer exact-match per k, plus per-pass node accuracy and agreement."""
    model.eval()
    rng = np.random.default_rng(999)
    acc, pacc, agree = {}, {}, {}
    for k in range(1, kmax + 1):
        ids = torch.full((n_per_k, seq), PAD, dtype=torch.long)
        apos = torch.zeros(n_per_k, dtype=torch.long)
        pos = torch.zeros(passes, n_per_k, dtype=torch.long)
        tgt = torch.zeros(passes, n_per_k, dtype=torch.long)
        succ = torch.full((n_per_k, NNODE), -1, dtype=torch.long)
        for b in range(n_per_k):
            txt, ap, sp, stg, _m = gen_one(k, n_edges, rng, tail=tail)
            t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            ids[b, : len(t)] = t
            apos[b] = ap
            ch = [go_node(txt)] + list(stg)
            for p in range(passes):
                pos[p, b] = sp[min(p, k - 1)]
                tgt[p, b] = ch[min(p + 1, k)]
            for i in range(k):
                succ[b, ch[i]] = ch[i + 1]
        ids, apos, pos, tgt, succ = ids.to(DEV), apos.to(DEV), pos.to(DEV), tgt.to(DEV), succ.to(DEV)
        lg, lg_list = run_forward(model, head, captured, ids)
        ok = torch.ones(n_per_k, dtype=torch.bool)
        ar = torch.arange(n_per_k, device=DEV)
        for j in range(2):
            ok &= lg[ar, apos + j - 1].argmax(-1).cpu() == ids[ar, apos + j].cpu()
        acc[k] = float(ok.float().mean())
        pacc[k] = [float((lg_list[p][ar, pos[p]].argmax(-1) == tgt[p]).float().mean()) for p in range(passes)]
        agree[k] = [float((lg_list[p][ar, pos[p]].argmax(-1) == lg_list[p - 1][ar, pos[p - 1]].argmax(-1)).float().mean())
                    for p in range(1, passes)]
    model.train()
    return acc, pacc, agree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--nedges", type=int, default=12)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--proxmode", choices=["cur", "self", "none"], default="cur")
    ap.add_argument("--prox_weight", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--out", required=False)
    ap.add_argument("--log", required=False)
    ap.add_argument("--tail", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model, head, captured = build_prox(a.seq, a.passes)
    params = list(model.parameters()) + (list(head.parameters()) if a.proxmode != "none" else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    nparam = sum(p.numel() for p in params)
    cfg = {"passes": a.passes, "proxmode": a.proxmode, "kmax": a.kmax, "nedges": a.nedges, "tail": a.tail,
           "steps": a.steps, "batch": a.batch, "params": nparam}
    print(json.dumps({"stage": "init", **cfg}), flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps({"stage": "init", **cfg}) + "\n")

    base, base_pacc, _ = eval_passes(model, head, captured, a.kmax, a.nedges, a.seq, a.eval_n, a.passes, a.tail)
    print(json.dumps({"stage": "init_acc", "acc": base, "pass_acc": base_pacc}), flush=True)

    t0 = time.time()
    for step in range(1, a.steps + 1):
        ids, mask, pos, tgt, succ, _ks = gen_batch_prox(a.batch, a.kmax, a.nedges, rng, a.seq, a.passes, a.tail)
        ids, mask = ids.to(DEV), mask.to(DEV)
        pos, tgt, succ = pos.to(DEV), tgt.to(DEV), succ.to(DEV)
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lg, lg_list = run_forward(model, head, captured, ids)
        loss = answer_loss(lg, ids, mask)
        pl, ag = 0.0, 0.0
        if a.proxmode != "none":
            pl, ag = prox_loss(lg_list, pos, tgt, succ, a.proxmode)
            loss = loss + a.prox_weight * pl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 100 == 0:
            rec = {"stage": "train", "step": step, "loss": round(float(loss), 4),
                   "lr": lr, "elapsed_s": round(time.time() - t0, 1)}
            if a.proxmode != "none":
                rec["prox_loss"] = round(float(pl), 4)
                rec["pass_agree"] = round(float(ag), 4)
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if step % a.eval_every == 0:
            acc, pacc, agree = eval_passes(model, head, captured, a.kmax, a.nedges, a.seq, a.eval_n, a.passes, a.tail)
            rec = {"stage": "eval", "step": step, "acc": acc, "pass_acc": pacc,
                   "pass_agree": agree, "mean": sum(acc.values()) / len(acc)}
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    acc, pacc, agree = eval_passes(model, head, captured, a.kmax, a.nedges, a.seq, a.eval_n * 2, a.passes, a.tail)
    rec = {"stage": "final", "acc": acc, "pass_acc": pacc, "pass_agree": agree,
           "mean": sum(acc.values()) / len(acc), "init": base, "init_pass_acc": base_pacc,
           "elapsed_s": round(time.time() - t0, 1), **cfg}
    print(json.dumps(rec), flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if a.out:
        torch.save({"model": model.state_dict(), "head": head.state_dict(), "arch": "Rebar6",
                    "d": 256, "layers": 8, "heads": 8, "acc": acc, **cfg}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
