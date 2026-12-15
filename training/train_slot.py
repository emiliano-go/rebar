"""Train the byte-level slot tagger: Rebar6 trunk + a 5-way BIO head
(O, B-num, I-num, B-str, I-str) on the norm output that feeds the vocab
projection (v6.py line ~620: logits = linear(norm(h), emb.weight) - a
forward hook on self.norm taps exactly that). CE over all bytes,
class-weighted (O dominates). Trunk unfrozen (the decoder recipe);
weights-only doctrine: use_index off at train AND inference time.

Usage:
  python3 train_slot.py --data /data/ornith-byte/slot_x \
      --out /data/ornith-byte/rebar8_slot_v1.pt
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tool_system"))
_ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eclipse", "src")
if os.path.isdir(_ecl):
    sys.path.insert(0, _ecl)
from v6 import Rebar6  # noqa: E402

BASE = "/data/ornith-byte/rebar8_v6_clean.pt"
MAXLEN = 192
TAG = {"O": 0, "B-num": 1, "I-num": 2, "B-str": 3, "I-str": 4}
PAD = 259


def rows(path):
    return [json.loads(l_) for l_ in open(path) if l_.strip()]


def encode(r):
    t = r["text"]
    if not t.isascii() or not t or len(t) > MAXLEN:
        return None
    ids = list(t.encode())
    tags = [0] * len(ids)
    for s, e, kind in r.get("spans", []):
        tags[s] = TAG["B-" + kind]
        for j in range(s + 1, e):
            tags[j] = TAG["I-" + kind]
    return ids, tags


def batches(data, bs):
    for i in range(0, len(data), bs):
        yield data[i:i + bs]


def spans_of(tags):
    out, i = [], 0
    while i < len(tags):
        if tags[i] in (1, 3):
            j = i + 1
            want = 2 if tags[i] == 1 else 4
            while j < len(tags) and tags[j] == want:
                j += 1
            out.append((i, j, "num" if tags[i] == 1 else "str"))
            i = j
        else:
            i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/ornith-byte/slot_x")
    ap.add_argument("--out", default="/data/ornith-byte/rebar8_slot_v1.pt")
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = [x for x in (encode(r) for r in rows(
        os.path.join(args.data, "train.jsonl"))) if x]
    va = [x for x in (encode(r) for r in rows(
        os.path.join(args.data, "val.jsonl"))) if x]
    print("train %d val %d dev %s" % (len(tr), len(va), dev), flush=True)

    # class weights from inverse frequency (O-heavy)
    cnt = torch.zeros(5)
    for _, tags in tr:
        for t in tags:
            cnt[t] += 1
    w = (cnt.sum() / cnt.clamp(min=1)).clamp(max=6.0)
    w[0] = w[0].clamp(max=0.5)
    print("tag counts", cnt.long().tolist(), "weights",
          [round(float(x), 2) for x in w], flush=True)

    m = Rebar6(d=128, layers=8, levels=4, gdn2=True, use_index=False,
              exact_every=4, moe=True, zp=True)
    ck = torch.load(BASE, map_location="cpu", weights_only=True)
    m.load_state_dict(ck["model"], strict=False)
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.tag_head = nn.Linear(128, 5)
    m.to(dev)
    cap = {}

    def _hook(mod, inp, out):
        cap["h"] = out

    m.norm.register_forward_hook(_hook)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr)

    def forward_tags(batch):
        B = len(batch)
        T = max(len(ids) for ids, _ in batch)
        ids = torch.full((B, T), PAD, dtype=torch.long)
        tg = torch.full((B, T), -100, dtype=torch.long)
        for b, (ii, tt) in enumerate(batch):
            ids[b, :len(ii)] = torch.tensor(ii)
            tg[b, :len(tt)] = torch.tensor(tt)
        ids = ids.to(dev)
        tg = tg.to(dev)
        m(ids)
        tl = m.tag_head(cap["h"])
        mask = tg >= 0
        loss = F.cross_entropy(tl[mask], tg[mask], weight=w.to(dev))
        return loss, tl, tg, mask

    rng = __import__("random").Random(0)
    t0 = time.time()
    step = 0
    while step < args.steps:
        rng.shuffle(tr)
        for batch in batches(tr, args.bs):
            loss, tl, tg, mask = forward_tags(batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 50 == 0:
                print("step %d loss %.3f (%.1fs)" %
                      (step, float(loss), time.time() - t0), flush=True)
            if step % 250 == 0 or step == args.steps:
                m.eval()
                with torch.no_grad():
                    tp = fp = fn_ = 0
                    for vb in batches(va, args.bs):
                        _, tl, tg, mask = forward_tags(vb)
                        pred = tl.argmax(-1).tolist()
                        for b in range(len(vb)):
                            pset = set(spans_of(pred[b][
                                :int(mask[b].sum())]))
                            gold = set(spans_of(vb[b][1]))
                            tp += len(pset & gold)
                            fp += len(pset - gold)
                            fn_ += len(gold - pset)
                    prec = tp / max(1, tp + fp)
                    rec = tp / max(1, tp + fn_)
                    f1 = 2 * prec * rec / max(1e-9, prec + rec)
                    print("VAL step %d span P %.3f R %.3f F1 %.3f "
                          "(tp %d fp %d fn %d)" %
                          (step, prec, rec, f1, tp, fp, fn_), flush=True)
                m.train()
            if step >= args.steps:
                break
    gates = {n: float(m.gates.value(n)) for n in m.gates.names}
    torch.save({"model": m.state_dict(), "gates": gates, "steps": step},
               args.out)
    print("saved %s (%d steps, %.1f min)" %
          (args.out, step, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
