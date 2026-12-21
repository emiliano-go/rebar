"""Re-measure the three local evidence claims of finding 09 on the real arm.

Claims:
  1. 68.7% of val target bytes are verbatim substrings (len >= 2) of user text.
  2. 99.7% are covered by prompt copy or a 4-gram template dictionary (1,977
     entries, greedy longest match).
  3. A 32k-parameter bilinear pointer head on frozen hidden states reaches
     93.97% top-1 / 99.8% top-5 on held-out rows.

Run:
  TMPDIR=/data/agent-work/tmp .venv/bin/python evidence.py --train-rows 800 --val-rows 200
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C


def pointer_data(rows, hidden):
    out = []
    for row, h in zip(rows, hidden):
        prompt = bytes(row["text"], "utf-8")
        target = bytes(row["target"], "utf-8")
        mapping = C.align_target_to_prompt(prompt, target)
        hh = h["h"]
        p = h["prompt_end"]
        qpos, src = [], []
        for k, s in enumerate(mapping):
            if s is None:
                continue
            q = p + k - 1
            if 0 <= q < hh.shape[0] and 0 <= s < p:
                qpos.append(q)
                src.append(s)
        if qpos:
            out.append({"h": hh, "prompt_end": p,
                        "qpos": torch.tensor(qpos, dtype=torch.long),
                        "src": torch.tensor(src, dtype=torch.long)})
    return out


class PointerProbe(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.temp = nn.Parameter(torch.tensor(1.0 / math.sqrt(d)))

    def scores(self, hq, hk):
        return (self.q(hq) @ self.k(hk).T) * self.temp


def train_probe(data, steps=400, lr=1e-3, seed=0):
    d = data[0]["h"].shape[1]
    model = PointerProbe(d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(seed)
    for step in range(steps):
        i = int(torch.randint(len(data), (1,), generator=rng))
        row = data[i]
        h = row["h"]
        scores = model.scores(h[row["qpos"]], h[1:row["prompt_end"]])
        loss = F.cross_entropy(scores, row["src"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.inference_mode()
def eval_probe(model, data):
    top1 = top5 = n = 0
    chance = 0.0
    for row in data:
        h = row["h"]
        scores = model.scores(h[row["qpos"]], h[1:row["prompt_end"]])
        rank = scores.argsort(dim=-1, descending=True)
        hit = (rank == row["src"][:, None])
        top1 += int(hit[:, :1].any(dim=1).sum())
        top5 += int(hit[:, :5].any(dim=1).sum())
        n += len(row["src"])
        chance += len(row["src"]) / max(1, row["prompt_end"] - 1)
    return {"n": n, "top1": top1 / max(1, n), "top5": top5 / max(1, n),
            "chance": chance / max(1, n),
            "params": sum(p.numel() for p in model.parameters())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-rows", type=int, default=800)
    ap.add_argument("--val-rows", type=int, default=200)
    ap.add_argument("--probe-steps", type=int, default=400)
    ap.add_argument("--cache-dir", default="/data/agent-work/tmp")
    ap.add_argument("--out", default="evidence.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("SPAN_THREADS", "16")))
    train_all, val_all = C.load_intent()
    train = train_all[:args.train_rows]
    val = val_all[:args.val_rows]

    # ---- claims 1 and 2: no model needed -------------------------------
    entries, counts = C.build_template_entries([r["target"] for r in train])
    entries_full, _counts_full = C.build_template_entries(
        [r["target"] for r in train_all])
    tset = set(entries)
    tset_full = set(entries_full)
    cov = {}
    for name, rows, templates in (
            ("val_sample", val, tset),
            ("val_sample_non_none", [r for r in val if r["target"] != "none"], tset),
            ("val_full", val_all, tset_full),
            ("val_full_non_none", [r for r in val_all if r["target"] != "none"], tset_full)):
        c = n = 0
        gc = gt = gp = gf = gs = 0
        for r in rows:
            target = bytes(r["target"], "utf-8")
            prompt = bytes(r["text"], "utf-8")
            a, b = C.byte_pair_coverage(target, prompt)
            c += a
            n += b
            _c, _t, _p, _f, _s = C.greedy_cover(target, prompt, templates)
            gc += _c
            gt += _t
            gp += _p
            gf += _f
            gs += _s
        cov[name] = {
            "rows": len(rows), "target_bytes": n,
            "verbatim_pair_coverage": c / max(1, n),
            "greedy_cover": gc / max(1, n),
            "greedy_template_bytes": gt, "greedy_pointer_bytes": gp,
            "greedy_fallback_bytes": gf, "greedy_steps": gs,
        }

    # ---- claim 3: frozen hidden states + 32k pointer probe -------------
    tr_ex = [{"ids": C.encode_example(r["text"], r["target"])[0],
              "prompt_end": C.encode_example(r["text"], r["target"])[1],
              "text": r["text"], "target": r["target"]} for r in train]
    va_ex = [{"ids": C.encode_example(r["text"], r["target"])[0],
              "prompt_end": C.encode_example(r["text"], r["target"])[1],
              "text": r["text"], "target": r["target"]} for r in val]
    model, ck = C.load_model()
    t0 = time.time()
    tr_path = os.path.join(args.cache_dir, "spandecode_ev_tr_%d.pt" % len(tr_ex))
    va_path = os.path.join(args.cache_dir, "spandecode_ev_va_%d.pt" % len(va_ex))
    if os.path.exists(tr_path):
        _e, tr_h = C.load_cached(tr_path)
    else:
        tr_h = C.extract_hidden(model, tr_ex)
        C.cache_hidden(tr_path, tr_ex, tr_h)
    if os.path.exists(va_path):
        _e, va_h = C.load_cached(va_path)
    else:
        va_h = C.extract_hidden(model, va_ex)
        C.cache_hidden(va_path, va_ex, va_h)
    extract_s = time.time() - t0

    tr_pd = pointer_data(train, tr_h)
    va_pd = pointer_data(val, va_h)
    t1 = time.time()
    probe = train_probe(tr_pd, steps=args.probe_steps)
    probe_s = time.time() - t1
    probe_metrics = eval_probe(probe, va_pd)

    out = {
        "checkpoint": C.CKPT,
        "params": sum(p.numel() for p in model.parameters()),
        "intent_dir": C.INTENT_DIR,
        "train_rows": len(train), "val_rows": len(val),
        "template_entries": len(entries),
        "template_entries_full_train": len(entries_full),
        "template_ngram": C.TEMPLATE_N,
        "coverage": cov,
        "pointer_probe": probe_metrics,
        "seconds": {"extract": extract_s, "probe_train": probe_s},
        "load_report": ck["_load_report"],
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
