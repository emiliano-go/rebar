"""Deep-trace corpus and trainer: a task that needs the window and needs depth.

Why this exists: every mechanism measured so far was priced against TinyStories,
where 94.6% of targets are literal copies within 192 bytes and the model's
measured influence dies at 16-32 bytes (xreach.py). Nothing there can show a
benefit, so this generates a task where the answer is provably not local:

    TRACE 3
    ab>cd
    ef>gh
    ...
    GO ab
    ???
    ANS <node reached after 3 hops>

The edge whose source matches the current node can sit 70+ bytes before the
query, so a 32-byte-effective model cannot find it by locality. Hop i+1 consumes
hop i's result, so the task also has serial depth k, which is the thing
"thinking" is supposed to buy.

Format is fixed-width so a byte model can parse it, nodes are two bytes from an
8-letter alphabet (64 distinct), and every example has one exact answer.

Modes:
  --sample N     print N examples and exit (no model)
  (default)      train, then report exact-match accuracy per k

--steppred adds the step-predictor of arXiv:2611.31015: one linear head that
reads each intermediate node from the hidden state at its own '?' token, used
only during training. That is the published trick for extending latent depth.
"""

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402

DEV = "cuda"
VOCAB = 260
PAD = 257
ALPHA = "abcdefgh"          # 8 letters -> 64 two-byte node names
NNODE = 64


def node_name(i):
    return (ALPHA[i // 8] + ALPHA[i % 8]).encode()


NODE_BYTES = [node_name(i) for i in range(NNODE)]


def gen_one(k, n_edges, rng, tail=False):
    """One example. Returns (bytes, answer_pos, step_pos, step_targets, meta).

    tail=True makes one distractor edge continue *from* the answer node, so the
    path starting at the GO node now runs past the answer. Without it the answer
    is always the end of that path, which is a k-independent shortcut ("walk to
    the end"); with it, only counting k hops gives the right node.
    """
    need = k + 1 + 2 * max(0, n_edges - k)
    ids = rng.permutation(NNODE)[:need].tolist()
    chain, rest = ids[: k + 1], ids[k + 1:]

    edges = [(chain[i], chain[i + 1]) for i in range(k)]
    off = 0
    if tail and n_edges > k:
        edges.append((chain[k], rest[0]))
        off = 1
    for j in range(n_edges - k - off):
        edges.append((rest[off + 2 * j], rest[off + 2 * j + 1]))
    order = rng.permutation(len(edges))
    edges = [edges[i] for i in order]

    buf = bytearray(b"TRACE %d\n" % k)
    for s, d in edges:
        buf += node_name(s) + b">" + node_name(d) + b"\n"
    buf += b"GO " + node_name(chain[0]) + b"\n"
    step_pos = []
    for _ in range(k):
        step_pos.append(len(buf))
        buf += b"?"
    buf += b"\n"
    buf += b"ANS "
    answer_pos = len(buf)
    ans = node_name(chain[k])
    buf += ans + b"\n"
    return bytes(buf), answer_pos, step_pos, [chain[i + 1] for i in range(k)], {"k": k, "ans": ans}


def gen_batch(bs, kmax, n_edges, rng, seq):
    ids = torch.full((bs, seq), PAD, dtype=torch.long)
    mask = torch.zeros((bs, seq), dtype=torch.bool)
    step_idx = torch.full((bs, kmax), -1, dtype=torch.long)
    step_tgt = torch.full((bs, kmax), -1, dtype=torch.long)
    ks = torch.zeros(bs, dtype=torch.long)
    metas = []
    for b in range(bs):
        k = int(rng.integers(1, kmax + 1))
        txt, apos, spos, stg, meta = gen_one(k, n_edges, rng)
        assert len(txt) <= seq, f"example {len(txt)} > seq {seq}"
        t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
        ids[b, : len(t)] = t
        # predict the two answer bytes: targets at apos and apos+1
        mask[b, apos - 1] = True
        mask[b, apos] = True
        for i, p in enumerate(spos):
            step_idx[b, i] = p
            step_tgt[b, i] = stg[i]
        ks[b] = k
        metas.append(meta)
    return ids, mask, step_idx, step_tgt, ks, metas


def build(kmax, n_edges, steppred, d=256, layers=8, seq=192):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    model = Rebar6(d=d, layers=layers, heads=d // 32, tile=1024, **kw).to(DEV)
    head = None
    captured = {}
    if steppred:
        head = torch.nn.Linear(d, NNODE).to(DEV)

        def hook(_m, _i, out):
            captured["h"] = out[0] if isinstance(out, tuple) else out

        # capture the last block's output: the deepest representation available
        last = model.blocks[-1] if hasattr(model, "blocks") else None
        if last is None:
            raise RuntimeError("model has no .blocks; hook target unknown")
        last.register_forward_hook(hook)
    return model, head, captured


def forward(model, ids):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    return lg.float()


def answer_loss(lg, ids, mask):
    tgt = ids[:, 1:].contiguous()
    return F.cross_entropy(lg[:, :-1].contiguous().view(-1, VOCAB), tgt.view(-1),
                           reduction="none")[mask[:, :-1].contiguous().view(-1)].mean()


def step_loss(captured, head, step_idx, step_tgt):
    h = captured["h"]
    b, kmax = step_idx.shape
    sel = []
    tgt = []
    for i in range(b):
        for j in range(kmax):
            p = int(step_idx[i, j])
            if p >= 0:
                sel.append((i, p))
                tgt.append(int(step_tgt[i, j]))
    if not sel:
        return None
    ix = torch.tensor([s[0] for s in sel], device=h.device)
    px = torch.tensor([s[1] for s in sel], device=h.device)
    hv = h[ix, px]
    return F.cross_entropy(head(hv), torch.tensor(tgt, device=h.device))


@torch.no_grad()
def evaluate(model, kmax, n_edges, seq, n_per_k):
    model.eval()
    rng = __import__("numpy").random.default_rng(999)
    out = {}
    for k in range(1, kmax + 1):
        ids = torch.full((n_per_k, seq), PAD, dtype=torch.long)
        apos = torch.zeros(n_per_k, dtype=torch.long)
        for b in range(n_per_k):
            txt, ap, _sp, _st, _m = gen_one(k, n_edges, rng)
            t = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
            ids[b, : len(t)] = t
            apos[b] = ap
        ids = ids.to(DEV)
        lg = forward(model, ids)
        # greedy 2-byte answer, teacher-forced position by position
        ok = torch.ones(n_per_k, dtype=torch.bool)
        cur = ids.clone()
        for j in range(2):
            pos = apos + j - 1
            lgj = lg[torch.arange(n_per_k, device=DEV), pos]
            pred = lgj.argmax(-1)
            ok &= pred.cpu() == ids[torch.arange(n_per_k), apos + j].cpu()
        out[k] = float(ok.float().mean())
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--nedges", type=int, default=12)
    ap.add_argument("--seq", type=int, default=192)
    ap.add_argument("--steppred", action="store_true")
    ap.add_argument("--sp_weight", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_n", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--out", required=False)
    ap.add_argument("--log", required=False)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import numpy as np
    if a.sample:
        rng = np.random.default_rng(a.seed)
        for _ in range(a.sample):
            k = int(rng.integers(1, a.kmax + 1))
            txt, apos, spos, stg, meta = gen_one(k, a.nedges, rng)
            print("---", meta, "len", len(txt), "anspos", apos, "steppos", spos)
            print(txt.decode("latin1"))
        return

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    model, head, captured = build(a.kmax, a.nedges, a.steppred, seq=a.seq)
    params = list(model.parameters()) + (list(head.parameters()) if head else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    nparam = sum(p.numel() for p in params)
    print(f"params {nparam} steppred={a.steppred} kmax={a.kmax} nedges={a.nedges} seq={a.seq}", flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps({"stage": "init", "params": nparam, "steppred": a.steppred,
                                "kmax": a.kmax, "nedges": a.nedges, "lr": a.lr,
                                "batch": a.batch, "steps": a.steps}) + "\n")

    base = evaluate(model, a.kmax, a.nedges, a.seq, a.eval_n)
    print("init acc", {k: round(v, 4) for k, v in base.items()}, flush=True)

    t0 = time.time()
    for step in range(1, a.steps + 1):
        ids, mask, sidx, stgt, _ks, _m = gen_batch(a.batch, a.kmax, a.nedges, rng, a.seq)
        ids = ids.to(DEV)
        mask = mask.to(DEV)
        sidx = sidx.to(DEV)
        stgt = stgt.to(DEV)
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        lg = forward(model, ids)
        loss = answer_loss(lg, ids, mask)
        sl = None
        if head is not None:
            sl = step_loss(captured, head, sidx, stgt)
            if sl is not None:
                loss = loss + a.sp_weight * sl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 100 == 0:
            rec = {"stage": "train", "step": step, "loss": float(loss), "lr": lr,
                   "elapsed_s": round(time.time() - t0, 1)}
            if sl is not None:
                rec["step_loss"] = float(sl)
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if step % a.eval_every == 0:
            acc = evaluate(model, a.kmax, a.nedges, a.seq, a.eval_n)
            rec = {"stage": "eval", "step": step, "acc": acc,
                   "mean": sum(acc.values()) / len(acc)}
            print(json.dumps(rec), flush=True)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
        if (time.time() - t0) / 60 > a.minutes:
            print("time budget hit", flush=True)
            break

    acc = evaluate(model, a.kmax, a.nedges, a.seq, a.eval_n * 2)
    rec = {"stage": "final", "acc": acc, "mean": sum(acc.values()) / len(acc),
           "init": base, "params": nparam, "steppred": a.steppred,
           "elapsed_s": round(time.time() - t0, 1)}
    print(json.dumps(rec), flush=True)
    if a.log:
        with open(a.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if a.out:
        torch.save({"model": model.state_dict(), "arch": "Rebar6", "d": 256, "layers": 8,
                    "heads": 8, "tile": 1024, "steps": a.steps, "acc": acc,
                    "steppred": a.steppred, "kmax": a.kmax, "nedges": a.nedges}, a.out)
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
