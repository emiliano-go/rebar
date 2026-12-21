#!/usr/bin/env python3
"""Frozen-head pointer probe on the real Rebar 3.08M arm's hidden states.

The question C2 leaves open is not whether a span alphabet can *represent* gold
arguments (span_study measures that) but whether the frozen 3.08M hidden states
linearly expose which span to point at.  This trains a small pointer head on
top of frozen states, with a row-level train/test split (no test training), and
sweeps its rank so accuracy can be read against parameter count and training
set size.

Head:  q = Wq e(arg)                       e = hashed bag of the argument's
      s_j = q^T U V^T h_j                  name/type/description
      length ~ softmax(L q)                j over word starts
Params: F*128 (Wq) + 2*128*r (U,V) + 128*6 (length).

Reported: start top-1/top-5, length accuracy, span EM (the copied word span is
an accepted alternative), and the same for rank sweep and train-size sweep.

Run with the CPU torch env:
  /data/agent-work/tmp/torchenv/bin/python pointer_probe.py
"""
import json
import os
import re
import sys
import zlib
from collections import Counter

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import span_study as S  # noqa: E402

DATA = os.path.join(HERE, "results", "pointer-data.npz")
OUT = os.path.join(HERE, "results", "pointer-probe.json")
FEAT = 64
MAXLEN = 6
BFCL_DATA = os.environ.get("BFCL_OFFICIAL_DATA", (
    "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data"))


def accepted_table():
    """(id, fn, arg) -> accepted string spellings, from the official rows."""
    out = {}
    for cat in ("simple", "multiple", "parallel"):
        qpath = os.path.join(BFCL_DATA, "BFCL_v3_%s.json" % cat)
        apath = os.path.join(BFCL_DATA, "possible_answer",
                             "BFCL_v3_%s.json" % cat)
        if not (os.path.exists(qpath) and os.path.exists(apath)):
            continue
        insts = {d["id"]: d for d in S.load(qpath)}
        for d in S.load(apath):
            inst = insts.get(d["id"])
            if not inst:
                continue
            specs = {f["name"]: f for f in inst["function"]}
            for g in d["ground_truth"]:
                for fn, args in g.items():
                    spec = specs.get(fn) or {}
                    for arg, raw in args.items():
                        prop = S.prop_of(spec, arg)
                        out[(d["id"], fn, arg)] = [
                            a for a in S.alts(raw, prop) if isinstance(a, str)]
    return out


def hashed(arg, typ, desc):
    e = np.zeros(FEAT, dtype=np.float32)
    toks = ([(t, 3.0) for t in re.findall(r"[a-z0-9]+", arg.lower())]
            + [(t, 2.0) for t in re.findall(r"[a-z0-9]+", str(typ).lower())]
            + [(t, 1.0) for t in re.findall(r"[a-z0-9]+", desc.lower())])
    for tok, w in toks:
        e[hash(tok) % FEAT] += w
    n = np.linalg.norm(e)
    return e / n if n else e


def load_rows():
    blob = np.load(DATA, allow_pickle=False)
    meta = json.loads(str(blob["meta"]))
    accepted = accepted_table()
    rows = []
    for i, m in enumerate(meta):
        h = blob["h%03d" % i].astype(np.float32)
        words = [(x.start(), x.end()) for x in re.finditer(r"\S+", m["text"])]
        rows.append({"id": m["id"], "cat": m["category"], "h": h,
                     "text": m["text"], "words": words,
                     "args": [dict(a, accepted=accepted.get(
                         (m["id"], a["fn"], a["arg"]), [a["value"]]))
                         for a in m["args"]
                         if a["start"] in {w for w, _ in words}
                         and a["end"] in {e for _, e in words}]})
    return rows


def word_index(words, pos):
    for i, (a, b) in enumerate(words):
        if a <= pos < b:
            return i
    return None


class Set:
    def __init__(self, rows):
        self.items = []
        for r in rows:
            for a in r["args"]:
                sw = word_index(r["words"], a["start"])
                ew = word_index(r["words"], a["end"] - 1)
                if sw is None or ew is None or ew < sw:
                    continue
                words = [r["text"][x:y] for x, y in r["words"]]
                gold = " ".join(words[sw:ew + 1])
                self.items.append({
                    "row": r["id"], "cat": r["cat"],
                    "hs": r["h"][[w for w, _ in r["words"]]],
                    "words": words, "starts": list(range(len(words))),
                    "sw": sw, "nwords": ew - sw + 1, "gold": gold,
                    "accepted": a["accepted"] or [gold],
                    "e": hashed(a["arg"], a["type"], a["desc"]),
                    "arg": a["arg"], "type": a["type"]})
        self.rows = sorted({r["id"] for r in rows})


def split(items, test_frac=0.4):
    rows = sorted({it["row"] for it in items})
    test = {r for r in rows if (zlib.crc32(r.encode()) % 100) < test_frac * 100}
    tr = [it for it in items if it["row"] not in test]
    te = [it for it in items if it["row"] in test]
    return tr, te


def batch(items):
    """Padded tensors: E (N,F), H (N,Tmax,128), mask (N,Tmax), pos (N,Tmax)."""
    E = torch.tensor(np.stack([it["e"] for it in items]))
    Tmax = max(len(it["words"]) for it in items)
    H = torch.zeros(len(items), Tmax, 128)
    mask = torch.zeros(len(items), Tmax, dtype=torch.bool)
    pos = torch.zeros(len(items), Tmax, dtype=torch.bool)
    lengths = []
    for i, it in enumerate(items):
        T = len(it["words"])
        H[i, :T] = torch.tensor(it["hs"])
        mask[i, :T] = True
        n = it["nwords"]
        m = [j + n <= T and " ".join(it["words"][j:j + n]) == it["gold"]
             for j in range(T)]
        if not any(m):
            m[it["sw"]] = True
        pos[i, :T] = torch.tensor(m)
        lengths.append(min(MAXLEN, it["nwords"]) - 1)
    return E, H, mask, pos, torch.tensor(lengths)


def train_eval(train, test, rank=8, epochs=120, seed=0, lr=0.02):
    torch.manual_seed(seed)
    Wq = torch.zeros(FEAT, 128, requires_grad=True)
    U = (torch.randn(128, rank) * 0.05).requires_grad_(True)
    V = (torch.randn(rank, 128) * 0.05).requires_grad_(True)
    L = torch.zeros(128, MAXLEN, requires_grad=True)
    params = [Wq, U, V, L]
    opt = torch.optim.Adam(params, lr=lr)
    E, H, mask, pos, lengths = batch(train)
    for _ in range(epochs):
        opt.zero_grad()
        q = E @ Wq
        s = torch.bmm(H @ V.T, (q @ U).unsqueeze(-1)).squeeze(-1)  # (N,Tmax)
        neg = torch.finfo(s.dtype).min
        logz = torch.logsumexp(s.masked_fill(~mask, neg), dim=1)
        logp = torch.logsumexp(s.masked_fill(~pos, neg), dim=1)
        loss = (logz - logp).mean()
        lce = torch.nn.functional.cross_entropy(q @ L, torch.tensor(lengths))
        (loss + lce).backward()
        opt.step()
    # eval
    with torch.no_grad():
        q = torch.tensor(np.stack([it["e"] for it in test])) @ Wq
        top1 = top5 = lenok = em = 0
        chance = []
        for i, it in enumerate(test):
            h = torch.tensor(it["hs"])
            s = (h @ V.T) @ (q[i] @ U)
            T = len(it["words"])
            order = torch.argsort(-s[:T])
            pred_len = int((q[i] @ L).argmax()) + 1
            chance.append(1.0 / T)
            top1 += int(order[0] == it["sw"])
            top5 += int(it["sw"] in order[:5].tolist())
            lenok += int(pred_len == it["nwords"])
            cand = " ".join(it["words"][int(order[0]):int(order[0]) + pred_len])
            em += int(any(S.norm(cand) == S.norm(a) for a in it["accepted"]))
        n = max(1, len(test))
    return {"top1": top1 / n, "top5": top5 / n, "len": lenok / n,
            "em": em / n, "chance": float(np.mean(chance)),
            "params": FEAT * 128 + 2 * 128 * rank + 128 * MAXLEN,
            "n_train": len(train), "n_test": len(test)}


def main():
    torch.set_num_threads(1)
    rows = load_rows()
    items = Set(rows).items
    tr, te = split(items)
    print("rows=%d args=%d train=%d test=%d"
          % (len(rows), len(items), len(tr), len(te)))
    if not tr or not te:
        print("REFUSE: split has an empty side; need more rows")
        return
    out = {"split": {"rows": len(rows), "args": len(items),
                     "train": len(tr), "test": len(te)},
           "rank_sweep": [], "size_sweep": []}
    for rank in (1, 4, 16, 64, 128):
        r = train_eval(tr, te, rank=rank)
        out["rank_sweep"].append({"rank": rank, **r})
        print("rank=%3d params=%6d top1=%.3f top5=%.3f len=%.3f em=%.3f "
              "(chance %.3f)" % (rank, r["params"], r["top1"], r["top5"],
                                r["len"], r["em"], r["chance"]))
    # train-size sweep at the best rank
    best = max(out["rank_sweep"], key=lambda r: r["em"])
    rank = best["rank"]
    rows_tr = sorted({it["row"] for it in tr})
    for frac in (0.25, 0.5, 1.0):
        keep = set(rows_tr[:max(1, int(len(rows_tr) * frac))])
        sub = [it for it in tr if it["row"] in keep]
        vals = [train_eval(sub, te, rank=rank, seed=s) for s in range(2)]
        r = {k: float(np.mean([v[k] for v in vals]))
             for k in ("top1", "top5", "len", "em")}
        out["size_sweep"].append({"frac": frac, "n_train": len(sub), **r})
        print("frac=%.2f n_train=%3d top1=%.3f em=%.3f"
              % (frac, len(sub), r["top1"], r["em"]))
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
