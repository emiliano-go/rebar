#!/usr/bin/env python3
"""Pointer-head operand-binding probe (candidate 17, PPD).

Synthetic task: a short memory of entity mentions plus a question that asks
about one entity using a *synonym* (bike/bicycle), so lexical overlap is not a
shortcut. A 32k-param bilinear pointer head over frozen hidden states must
select the asked entity's mention among distractors.

Trains only the head, on CPU, no LongMemEval data and no product code.
Writes pointer-head-probe.json.
"""
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(MAIN, "model"))
from loader import load_arm  # noqa: E402

CKPT = os.path.join(MAIN, "models/rebar-intent-v3d.pt")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/pointer-head-probe.json")
D = 128
R = 128  # 128*128*2 = 32768 params
L = 320
N = 800
BATCH = 16

PAIRS = [("bike", "bicycle"), ("lamp", "light"), ("kettle", "teapot"), ("couch", "sofa"),
         ("phone", "mobile"), ("jacket", "coat"), ("mug", "cup"), ("plant", "fern"),
         ("desk", "table"), ("camera", "camera"), ("guitar", "guitar"), ("printer", "printer"),
         ("sketch", "drawing"), ("notebook", "journal"), ("headphones", "earphones"),
         ("sneakers", "trainers"), ("backpack", "rucksack"), ("watch", "timepiece")]
ATTRS = ["bought", "cleaned", "fixed", "returned", "borrowed", "painted", "moved", "packed"]


def make_example(rng):
    n = rng.randint(3, 7)
    chosen = rng.sample(PAIRS, n)
    attr = rng.choice(ATTRS)
    target_i = rng.randrange(n)
    target_word, target_syn = chosen[target_i]
    sentences = []
    for i, (a, b) in enumerate(chosen):
        word = a if i != target_i else b  # memory uses the synonym for the target
        sentences.append(f"I {attr} the {word} on day {i + 1}.")
    rng.shuffle(sentences)
    question = f"Which item did I {attr}? I mean the {target_word}. Answer:"
    prompt = "Memory: " + " ".join(sentences) + "\nQuestion: " + question
    return prompt, target_syn


def mention_positions(prompt):
    out = []
    low = prompt.lower()
    for a, b in PAIRS:
        for w in {a, b}:
            start = 0
            while True:
                i = low.find(w, start)
                if i < 0:
                    break
                out.append((i, w))
                start = i + 1
    return sorted(out)


def main():
    t0 = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    rng = random.Random(0)
    model, _ = load_arm(CKPT)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    hs = {}

    def hook(mod, inp, out):
        hs.setdefault("chunks", []).append((out[0] if isinstance(out, tuple) else out).detach().float())

    handle = model.blocks[-1].register_forward_hook(hook)

    raw = []
    while len(raw) < N:
        prompt, target = make_example(rng)
        if len(prompt.encode()) > L - 2:
            continue
        cands = mention_positions(prompt)
        ti = next((j for j, (pos, w) in enumerate(cands) if w == target), None)
        if ti is None or len(cands) < 3:
            continue
        raw.append((prompt, [p for p, _ in cands], ti))
    print(f"generated {len(raw)} examples in {time.time()-t0:.1f}s", flush=True)

    feats = []
    for start in range(0, len(raw), BATCH):
        chunk = raw[start:start + BATCH]
        arr = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, (prompt, _, _) in enumerate(chunk):
            b = torch.tensor([x for x in prompt.encode()])
            arr[i, :len(b)] = b
        hs["chunks"] = []
        with torch.no_grad():
            model(arr)
        H = torch.cat(hs["chunks"], dim=1)  # [B, L, D]
        for i, (prompt, positions, ti) in enumerate(chunk):
            qpos = prompt.rindex("?", 0, prompt.index("Answer:"))
            feats.append((H[i], qpos, positions, ti))
        if start % (BATCH * 10) == 0:
            print(f"encoded {start+len(chunk)}/{len(raw)} in {time.time()-t0:.1f}s", flush=True)
    handle.remove()

    split = int(len(feats) * 0.8)
    train, test = feats[:split], feats[split:]

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.A = nn.Parameter(torch.randn(D, R) * 0.02)
            self.B = nn.Parameter(torch.randn(R, D) * 0.02)

        def forward(self, H, qpos, positions):
            q = H[qpos] @ self.A
            K = H[torch.tensor(positions)] @ self.B.T
            return K @ q

    head = Head()
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    for epoch in range(30):
        order = list(range(len(train)))
        random.Random(epoch).shuffle(order)
        total = 0.0
        for i in order:
            H, qpos, positions, ti = train[i]
            scores = head(H, qpos, positions)
            loss = F.cross_entropy(scores.unsqueeze(0), torch.tensor([ti]))
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss)
        if epoch % 5 == 0:
            print(f"epoch {epoch} loss {total/len(train):.4f} elapsed {time.time()-t0:.1f}s", flush=True)

    correct = 0
    for H, qpos, positions, ti in test:
        with torch.no_grad():
            pred = int(head(H, qpos, positions).argmax())
        correct += int(pred == ti)
    top1 = correct / len(test)
    first = sum(1 for _, _, positions, ti in test if ti == 0) / len(test)
    res = {"n_train": len(train), "n_test": len(test), "head_top1": round(top1, 4),
           "first_mention_top1": round(first, 4), "params": 2 * D * R,
           "chance": round(1 / (sum(len(p) for _, _, p, _ in test) / len(test)), 4),
           "elapsed_s": round(time.time() - t0, 1)}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
