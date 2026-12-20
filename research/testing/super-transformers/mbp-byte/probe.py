"""MBP-Byte probe: can the shipped 3.08M arm's hidden state recover byte 2?

One forward of the shipped arm at position t gives h_t (post-norm hidden).
The model's own head predicts byte t+1 from h_t.  This probe asks how much of
byte t+2 is already in h_t, with a small low-rank head that also sees the
embedding of byte t+1:

    b2_logits = W2 @ gelu(W1 @ [h_t ; emb[b1]] + c1) + c2

It trains that head on a train split of the corpus and reports, on held-out
text and on Rebar's own intent batteries:

  * CE of byte 2 with the true b1 (recoverability ceiling of the head)
  * CE of byte 2 with b1 = argmax of the shipped head (what decode would see)
  * top-1/top-3 accuracy for byte 2
  * per-byte BPB of the 2-byte scheme (CE1 + CE2)/2 against
      - the shipped arm alone (CE1 per byte)
      - two shipped forwards per 2 bytes ((CE1 + CE1_next)/2)
  * a bigram P(b2 | b1) reference, to show the head adds more than b1

CE1_next comes from the same batched forward (logits at t+1), so it is the
exact second-forward baseline, only without paying for the second forward.

CPU only.  Usage:
    python research/testing/super-transformers/mbp-byte/probe.py
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = "/home/eclipse/Documents/GitHub/rebar"
MODEL_DIR = os.path.join(ROOT, "model")
CKPT = os.path.join(ROOT, "models", "rebar-intent-v3d.pt")
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
TEXT_DIR = os.path.join(ROOT, "research", "prototypes", "super-transformers", "data", "text")

sys.path.insert(0, MODEL_DIR)
from loader import load_arm  # noqa: E402

VOCAB = 260
T = 512           # bytes per forward; the arm streams inside with window 128
LN2 = math.log(2.0)


def text_chunks(limit=None):
    files = sorted(glob.glob(os.path.join(TEXT_DIR, "*.txt")))
    for f in files:
        raw = open(f, "rb").read()
        ids = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
        for i in range(0, len(ids) - T, T):
            yield f, ids[i:i + T]
            if limit is not None:
                limit -= 1
                if limit <= 0:
                    return


def battery_text(root):
    """Every natural-language string in the intent batteries, in file order."""
    out = []
    for name in ("paraphrase_battery.json", "args_battery.json",
                 "pair_battery.json", "fallback_battery.json"):
        path = os.path.join(root, "tool_system", name)
        if not os.path.exists(path):
            continue
        data = json.load(open(path))

        def walk(x):
            if isinstance(x, str):
                out.append(x)
            elif isinstance(x, dict):
                for k, v in x.items():
                    if k in ("id", "kind", "label", "version", "seed", "note"):
                        continue
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(data.get("items", data))
    text = "\n".join(out) + "\n"
    return np.frombuffer(text.encode("utf-8", "replace"), dtype=np.uint8).astype(np.int64)


@torch.no_grad()
def collect(model, ids_chunks):
    """Run the arm and keep per-position (h_t, b1, b2, ce1, ce1_next)."""
    hs, b1s, b2s, ce1s, ce2s, ams = [], [], [], [], [], []
    for ids in ids_chunks:
        x = torch.from_numpy(ids)[None, :]
        logits, _bank, hn = model(x, return_hidden=True)
        lp = F.log_softmax(logits[0, :-2].float(), dim=-1)   # rows 0..T-3
        target1 = x[0, 1:-1]
        target2 = x[0, 2:]
        ce1 = F.nll_loss(lp, target1, reduction="none")
        ce2 = F.nll_loss(F.log_softmax(logits[0, 1:-1].float(), dim=-1), target2,
                         reduction="none")
        hs.append(hn[0, :-2].float().numpy())
        b1s.append(target1.numpy())
        b2s.append(target2.numpy())
        ce1s.append(ce1.numpy())
        ce2s.append(ce2.numpy())
        ams.append(logits[0, :-2].argmax(-1).numpy().astype(np.int64))
    return {
        "h": np.concatenate(hs),
        "b1": np.concatenate(b1s).astype(np.int64),
        "b2": np.concatenate(b2s).astype(np.int64),
        "ce1": np.concatenate(ce1s).astype(np.float64),
        "ce1_next": np.concatenate(ce2s).astype(np.float64),
        "b1_hat": np.concatenate(ams),
    }


class Head(nn.Module):
    def __init__(self, rank, use_b1, d=128):
        super().__init__()
        self.use_b1 = use_b1
        inp = d * (2 if use_b1 else 1)
        self.w1 = nn.Linear(inp, rank)
        self.w2 = nn.Linear(rank, VOCAB)

    def forward(self, h, emb_b1=None):
        x = torch.cat([h, emb_b1], dim=-1) if self.use_b1 else h
        return self.w2(F.gelu(self.w1(x), approximate="tanh"))


def train_head(head, emb, tr, epochs=6, bs=4096, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    h = torch.from_numpy(tr["h"])
    b1 = torch.from_numpy(tr["b1"])
    b2 = torch.from_numpy(tr["b2"])
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    n = len(h)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            e = emb[b1[idx]] if head.use_b1 else None
            loss = F.cross_entropy(head(h[idx], e), b2[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        losses.append(tot / n)
    return losses


@torch.no_grad()
def eval_head(head, emb, d):
    h = torch.from_numpy(d["h"])
    b1 = torch.from_numpy(d["b1"])
    b2 = torch.from_numpy(d["b2"])
    out = {}
    for cond in ("true",):
        eb = emb[b1]
        logits = head(h, eb)
        lp = F.log_softmax(logits, dim=-1)
        ce = F.nll_loss(lp, b2, reduction="none")
        top = lp.topk(5, dim=-1).indices
        acc1 = (top[:, 0] == b2).float().mean().item()
        acc3 = (top[:, :3] == b2[:, None]).any(-1).float().mean().item()
        acc5 = (top[:, :5] == b2[:, None]).any(-1).float().mean().item()
        out[cond] = {"ce": ce.mean().item(), "acc1": acc1, "acc3": acc3,
                     "acc5": acc5, "ce_median": ce.median().item()}
    return out


@torch.no_grad()
def eval_realistic(head, emb, d, argmax_b1):
    """b2 CE when b1 is the shipped head's argmax (decode reality)."""
    h = torch.from_numpy(d["h"])
    b1 = torch.from_numpy(argmax_b1)
    b2 = torch.from_numpy(d["b2"])
    lp = F.log_softmax(head(h, emb[b1]), dim=-1)
    ce = F.nll_loss(lp, b2, reduction="none")
    top = lp.topk(5, dim=-1).indices
    return {"ce": ce.mean().item(),
            "acc1": (top[:, 0] == b2).float().mean().item(),
            "acc3": (top[:, :3] == b2[:, None]).any(-1).float().mean().item(),
            "joint_pair_acc": ((top[:, 0] == b2) & (torch.from_numpy(argmax_b1) == torch.from_numpy(d["b1"]))).float().mean().item(),
            "b1_acc": (torch.from_numpy(argmax_b1) == torch.from_numpy(d["b1"])).float().mean().item()}


def bigram_ce(tr, d):
    counts = np.ones((VOCAB, VOCAB), dtype=np.float64)
    np.add.at(counts, (tr["b1"], tr["b2"]), 1.0)
    p = counts / counts.sum(1, keepdims=True)
    return float(-np.log(p[d["b1"], d["b2"]]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-chunks", type=int, default=120)
    ap.add_argument("--recollect", action="store_true")
    ap.add_argument("--val-chunks", type=int, default=40)
    ap.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    torch.set_num_threads(args.threads)

    t0 = time.time()
    model, ck = load_arm(CKPT)
    model.eval()
    emb = model.emb.weight.detach()
    print("arm loaded in %.1fs; params %d" % (time.time() - t0,
          sum(p.numel() for p in model.parameters())), flush=True)

    chunks = list(text_chunks())
    n_val = min(args.val_chunks, max(1, len(chunks) // 6))
    val_files = set(sorted({f for f, _ in chunks})[-max(1, len({f for f, _ in chunks}) // 5):])
    tr_ids = [c for f, c in chunks if f not in val_files][:args.train_chunks]
    va_ids = [c for f, c in chunks if f in val_files][:n_val]
    bat_ids = battery_text(ROOT)

    cache = os.path.join(RESULTS, "activations.npz")
    if os.path.exists(cache) and not args.recollect:
        z = np.load(cache)
        tr = {k: z["tr_" + k] for k in ("h", "b1", "b2", "ce1", "ce1_next", "b1_hat")}
        va = {k: z["va_" + k] for k in ("h", "b1", "b2", "ce1", "ce1_next", "b1_hat")}
        bt = {k: z["bt_" + k] for k in ("h", "b1", "b2", "ce1", "ce1_next", "b1_hat")}
        print("activations loaded from cache", flush=True)
        t0 = time.time()
    else:
        t0 = time.time()
        tr = collect(model, tr_ids)
        print("train collect %d pos in %.1fs" % (len(tr["h"]), time.time() - t0), flush=True)
        t0 = time.time()
        va = collect(model, va_ids)
        print("val collect %d pos in %.1fs" % (len(va["h"]), time.time() - t0), flush=True)
        # batteries: one continuous stream of battery sentences.
        bt = collect(model, [bat_ids[i:i + T] for i in range(0, len(bat_ids), T)])
        np.savez(cache, **{"tr_" + k: v for k, v in tr.items()},
                 **{"va_" + k: v for k, v in va.items()},
                 **{"bt_" + k: v for k, v in bt.items()})

    va_am, bt_am = va["b1_hat"], bt["b1_hat"]

    report = {
        "arm": CKPT,
        "params": sum(p.numel() for p in model.parameters()),
        "corpus": {"train_chunks": len(tr_ids), "val_chunks": len(va_ids),
                   "train_pos": int(len(tr["h"])), "val_pos": int(len(va["h"])),
                   "battery_pos": int(len(bt["h"])),
                   "val_files": sorted(val_files)},
        "baseline": {},
        "heads": {},
        "bigram": {"ce_b2_given_b1_val": bigram_ce(tr, va),
                   "ce_b2_given_b1_battery": bigram_ce(tr, bt)},
    }
    for name, d in (("val", va), ("battery", bt)):
        ce1 = float(d["ce1"].mean())
        ce1_next = float(d["ce1_next"].mean())
        report["baseline"][name] = {
            "ce1": ce1, "ppl1": math.exp(ce1), "bpb1": ce1 / LN2,
            "ce1_next": ce1_next, "ppl2_seq": math.exp((ce1 + ce1_next) / 2),
            "bpb2_seq": (ce1 + ce1_next) / 2 / LN2,
        }

    for rank in args.ranks:
        for use_b1 in (True, False):
            key = "r%d%s" % (rank, "_b1" if use_b1 else "_h")
            head = Head(rank, use_b1)
            t0 = time.time()
            losses = train_head(head, emb, tr)
            info = {"rank": rank, "use_b1": use_b1, "train_loss": losses,
                    "train_s": round(time.time() - t0, 1),
                    "params": sum(p.numel() for p in head.parameters())}
            info["val"] = eval_head(head, emb, va)["true"]
            info["battery"] = eval_head(head, emb, bt)["true"]
            info["val_realistic"] = eval_realistic(head, emb, va, va_am)
            info["battery_realistic"] = eval_realistic(head, emb, bt, bt_am)
            for name, d, am in (("val", va, va_am), ("battery", bt, bt_am)):
                ce1 = float(d["ce1"].mean())
                ce1_next = float(d["ce1_next"].mean())
                ce2 = info[name]["ce"]
                info[name]["mbp_ppl2"] = math.exp((ce1 + ce2) / 2)
                info[name]["mbp_bpb2"] = (ce1 + ce2) / 2 / LN2
                info[name]["gain_bpb_vs_seq"] = ((ce1 + ce1_next) / 2 - (ce1 + ce2) / 2) / LN2
            report["heads"][key] = info
            print("%-8s params %5d  val CE2 %.4f acc1 %.3f | battery CE2 %.4f acc1 %.3f | %.1fs"
                  % (key, info["params"], info["val"]["ce"], info["val"]["acc1"],
                     info["battery"]["ce"], info["battery"]["acc1"], info["train_s"]),
                  flush=True)
            if rank == 32 and use_b1:
                torch.save({"state_dict": head.state_dict(), "rank": rank,
                            "use_b1": use_b1},
                           os.path.join(RESULTS, "mbp_head_r32.pt"))
                w1 = head.w1.weight.detach().numpy()   # r x 256
                c1 = head.w1.bias.detach().numpy()
                w2 = head.w2.weight.detach().numpy()   # 260 x r
                c2 = head.w2.bias.detach().numpy()
                with open(os.path.join(RESULTS, "mbp_head_r32.bin"), "wb") as f:
                    np.array([rank, 128, VOCAB, 1], dtype=np.int32).tofile(f)
                    w1.astype(np.float32).tofile(f)
                    c1.astype(np.float32).tofile(f)
                    w2.astype(np.float32).tofile(f)
                    c2.astype(np.float32).tofile(f)

    report["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(RESULTS, "probe.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("MBP-PROBE-DONE", flush=True)


if __name__ == "__main__":
    main()
