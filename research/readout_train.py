"""Teach the readout to use a position-local index value.

§118 left one thing standing: with `index_val="next"` the index retrieves the
exact next byte for 8 of 8 needles at 1,048,628 bytes, and the model emits 0 of
8, because `idx_proj` and `idx_gate` only ever saw per-tile means. This trains
those two layers and nothing else, so a gain can only come from the readout.

The task is the smallest one that requires the index: plant a 16-byte span
early, copy it across at least one tile boundary, and supervise the byte after
the repeated 8-gram. The source is stored into the index when its tile is
processed; the destination reads it in a later tile, so the answer is only
available through the index and not through attention, which is masked past
1,280 bytes.

A fresh index is not allocated per step -- that would be 134 MB of churn at
2^18 slots. `reset()` invalidates every slot by clearing the 16 K-entry
fingerprint and seen vectors, which is what `retrieve` gates on, so the table
contents are unreachable without touching the 134 MB itself.
"""

import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
from byte_agent.shards import TargetDataset   # noqa: E402
from rebarloop_fast import load_model          # noqa: E402
from v6 import PersistentIndex                # noqa: E402

DEV = "cuda"
TILE = 1024
FAR = 1536      # above the 1,280-byte attention reach (report §65, §73)
ALPHA = np.array([b for b in range(33, 127) if b not in (34, 39, 92)])


def build_docs(n_docs=64):
    ds = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=8192)
    return [torch.as_tensor(ds[i][0]).tolist() for i in range(n_docs)]


def make_batch(docs, rng, seq, batch, reps, need_cross_tile=True):
    """Plant `reps` cross-tile repeats per sample and return (ids, targets).

    targets[i] lists the positions whose next byte is the planted answer.
    """
    ids = np.zeros((batch, seq), dtype=np.int64)
    sup = []
    for b in range(batch):
        doc = docs[int(rng.integers(0, len(docs)))]
        start = int(rng.integers(0, max(1, len(doc) - seq)))
        row = list(doc[start:start + seq])
        while len(row) < seq:
            row.append(32)
        tgt = []
        for _ in range(reps):
            for _attempt in range(200):
                # A tile boundary is not enough: attention reaches 1,280 bytes,
                # so a repeat 24 bytes back across a join is still solvable
                # without the index and trains the wrong path. FAR is set above
                # that reach so the answer is only available through the index.
                p = int(rng.integers(8, seq - FAR - 64))
                q = int(rng.integers(p + FAR, seq - 32))
                if need_cross_tile and (q // TILE) <= (p // TILE):
                    continue
                # A span copied out of real text is often predictable from its
                # own eight bytes, and the control measured exactly that: 0.75
                # with the index on and 0.75 with it off. Random printable bytes
                # make the ninth byte unguessable, so only the index can supply
                # it.
                span = [int(x) for x in rng.choice(ALPHA, 16)]
                row[p:p + 16] = span
                # The span's 8-gram must occur exactly once before q -- at p --
                # or the index could resolve it from some other place and the
                # credit would go somewhere the experiment did not intend. The
                # earlier version tested the destination's OLD bytes here, which
                # checked nothing at all.
                pref = list(span[:8])
                occ = [i for i in range(0, q - 7)
                       if row[i:i + 8] == pref and not (p <= i < p + 16)]
                if occ:
                    continue
                row[q:q + 16] = span
                tgt.append(q + 8)
                break
        ids[b] = row
        sup.append(tgt)
    return torch.tensor(ids, dtype=torch.long, device=DEV), sup


@torch.no_grad()
def evaluate(model, pi, docs, rng, seq, batch, reps, n_batches=4):
    model.eval()
    hit = tot = 0
    for _ in range(n_batches):
        ids, sup = make_batch(docs, rng, seq, batch, reps)
        pi.reset()
        lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pi)
        for b, tgt in enumerate(sup):
            for q in tgt:
                pred = int(lg[b, q - 1].argmax())
                hit += int(pred == int(ids[b, q]))
                tot += 1
    model.train()
    return hit, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v7.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bits", type=int, default=14)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--out", default="/data/ornith-byte/runs/ro_next.pt")
    ap.add_argument("--log", default="/data/ornith-byte/runs/ro_next.jsonl")
    a = ap.parse_args()

    model = load_model(a.ckpt)
    model.index_val = "next"
    for n, p in model.named_parameters():
        p.requires_grad_("idx_proj" in n or "idx_gate" in n)
    trained = [p for p in model.parameters() if p.requires_grad]
    print("training %d tensors, %d params"
          % (len(trained), sum(p.numel() for p in trained)), flush=True)

    pi = PersistentIndex(table_bits=a.bits, d=model.d, device=DEV)
    # Control before any training: the same task with the index switched off.
    # If it scores well without the index the task is solvable through attention
    # or the bank and cannot teach or measure the readout.
    docs = build_docs()
    h_on, n_on = evaluate(model, pi, docs, np.random.default_rng(99),
                          a.seq, a.batch, a.reps)
    model.use_index = False
    h_off, n_off = evaluate(model, pi, docs, np.random.default_rng(99),
                            a.seq, a.batch, a.reps)
    model.use_index = True
    print(json.dumps({"control": "pretrain", "index_on":
                      round(h_on / max(n_on, 1), 3),
                      "index_off": round(h_off / max(n_off, 1), 3)}),
          flush=True)
    rng = np.random.default_rng(0)
    opt = torch.optim.Adam(trained, lr=a.lr)
    log = open(a.log, "w", encoding="utf-8")
    t0 = time.time()

    for step in range(1, a.steps + 1):
        ids, sup = make_batch(docs, rng, a.seq, a.batch, a.reps)
        pi.reset()
        lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pi)
        losses, hits, tot = [], 0, 0
        for b, tgt in enumerate(sup):
            for q in tgt:
                losses.append(F.cross_entropy(lg[b, q - 1][None], ids[b, q][None]))
                hits += int(int(lg[b, q - 1].argmax()) == int(ids[b, q]))
                tot += 1
        if not losses:
            continue
        loss = torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % a.log_every == 0 or step == 1:
            ev_h, ev_n = evaluate(model, pi, docs, rng, a.seq, a.batch, a.reps)
            rec = {"step": step, "loss": round(float(loss), 4),
                   "train_acc": round(hits / max(tot, 1), 3),
                   "eval_acc": round(ev_h / max(ev_n, 1), 3),
                   "elapsed_s": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

    # Carry the source checkpoint's architecture metadata: load_model reads
    # arm_kw/arch to rebuild the organ set, and a checkpoint that omits them is
    # reloaded at defaults and fails every organ tensor.
    orig = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    torch.save({"model": model.state_dict(), "index_val": "next",
                "arm_kw": orig.get("arm_kw"), "arch": orig.get("arch", "Rebar7"),
                "gates": orig.get("gates"), "readout_only": True,
                "steps": a.steps}, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
