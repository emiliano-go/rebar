#!/usr/bin/env python3
"""Can a small pointer head on the arm's hidden states recover the copy source?

Follow-up to probe_extract.py (attention mass to the copied source is at chance).
Here a bilinear scorer (Wq, Wk: 128x128 each, 32k params) is trained on frozen
hidden states to pick, for each copied target byte, its source position among the
prompt positions. Split by row.

CPU only. Writes results/probe_extract_head.json.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402
from probe_extract import align  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
INTENT = "/data/ornith-byte/intent/val.jsonl"
EOT = 256
MAXLEN = 64


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    rows = []
    with open(INTENT) as fh:
        for line in fh:
            r = json.loads(line)
            prompt = bytes([EOT % 256, EOT // 256]) + r["text"].encode() + b"\ntool> "
            if len(prompt) + len(r["target"]) + 1 <= MAXLEN and len(r["text"]) > 6:
                rows.append((prompt, r["target"]))
            if len(rows) >= 300:
                break

    hs = []
    store = {}
    hook = model.norm.register_forward_hook(lambda m, i, o: store.__setitem__("h", o.detach().float()[0]))
    for prompt, target in rows:
        ids = prompt + target.encode() + b"\n"
        with torch.no_grad():
            model(torch.tensor([[b for b in ids]]))
        hs.append(store["h"].clone())
    hook.remove()

    pairs = []  # (row index, query position, source position)
    for ri, (prompt, target) in enumerate(rows):
        amap = align(prompt.decode("latin-1"), target)
        for i_t, src in enumerate(amap):
            if src < 0 or src >= len(prompt):
                continue
            pairs.append((ri, len(prompt) + i_t, src))
    n_rows = len(rows)
    cut = int(n_rows * 0.8)
    train = [p for p in pairs if p[0] < cut]
    test = [p for p in pairs if p[0] >= cut]

    torch.manual_seed(0)
    Wq = (torch.randn(128, 128) * 0.02).requires_grad_(True)
    Wk = (torch.randn(128, 128) * 0.02).requires_grad_(True)
    opt = torch.optim.Adam([Wq, Wk], lr=1e-3)

    def batch_loss(items):
        losses = []
        for ri, qi, sj in items:
            H = hs[ri]
            q = H[qi] @ Wq
            keys = H[:len(rows[ri][0])] @ Wk
            logits = keys @ q
            losses.append(torch.log_softmax(logits, -1)[sj])
        return -torch.stack(losses).mean()

    for step in range(400):
        idx = torch.randint(0, len(train), (64,))
        loss = batch_loss([train[int(i)] for i in idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    def evaluate(items):
        top1 = top5 = 0
        n = 0
        for ri, qi, sj in items:
            H = hs[ri]
            q = H[qi] @ Wq
            keys = H[:len(rows[ri][0])] @ Wk
            logits = keys @ q
            order = logits.argsort(descending=True)
            top1 += int(order[0] == sj)
            top5 += int(sj in order[:5].tolist())
            n += 1
        return {"n": n, "top1": top1 / max(1, n), "top5": top5 / max(1, n)}

    res_train = evaluate(train)
    res_test = evaluate(test)
    chance = sum(1 / len(rows[p[0]][0]) for p in test) / max(1, len(test))
    report = {"pairs": len(pairs), "train": res_train, "test": res_test,
              "chance_top1": chance, "params": 2 * 128 * 128}
    with open(os.path.join(RESULTS, "probe_extract_head.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
