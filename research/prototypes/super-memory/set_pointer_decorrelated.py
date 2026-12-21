#!/usr/bin/env python3
"""Decorrelated set-pointer protocol (cycle 8).

Fixes the three leaks in the voided probe:
  1. balanced mention counts (every entity appears exactly twice),
  2. permutation as training augmentation (position cannot be learned),
  3. held-out entity pairs for test (word-pair identity cannot be memorized).

Arm: synonym binding. The question uses one member of a pair, the memory uses
the other, and the test pairs are never seen in training. This asks whether the
head binds *semantics*, not a memorized pair table.

Pre-registered (before the run):
  - survive if permuted-test set F1 >= .60,
  - kill if permuted-test set F1 < .45,
  - otherwise inconclusive.
  Baselines on the same rows: select-all F1 = .40, first-two F1 = .40,
  random expected F1 ~ .20.

CPU only, one torch thread, no LongMemEval, no product code.
Writes set-pointer-decorrelated.json.
"""
import json
import os
import random
import re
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
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/set-pointer-decorrelated.json")
D, R, L, BATCH = 128, 128, 320, 16
N = int(os.environ.get("N", "300"))
LEXICAL = os.environ.get("LEXICAL") == "1"
RELATIONAL = os.environ.get("RELATIONAL") == "1"

PAIRS = [("bike", "bicycle"), ("lamp", "light"), ("kettle", "teapot"), ("couch", "sofa"),
         ("phone", "mobile"), ("jacket", "coat"), ("mug", "cup"), ("plant", "fern"),
         ("desk", "table"), ("camera", "camera"), ("guitar", "guitar"), ("printer", "printer"),
         ("sketch", "drawing"), ("notebook", "journal"), ("headphones", "earphones"),
         ("sneakers", "trainers"), ("backpack", "rucksack"), ("watch", "timepiece")]
ATTRS = ["used", "cleaned", "fixed", "packed", "moved", "painted"]
TRAIN_PAIRS = PAIRS[:12]
TEST_PAIRS = PAIRS[12:]


def make_example(rng, pairs):
    chosen = rng.sample(pairs, 4)
    attr = rng.choice(ATTRS)
    target_i = rng.randrange(4)
    target_word, target_syn = chosen[target_i]
    target_form = target_word if LEXICAL else target_syn
    lines, days = [], []
    day = 1
    for i, (a, b) in enumerate(chosen):
        for _ in range(2):  # balanced: exactly two mentions per entity
            word = target_form if i == target_i else a
            if RELATIONAL:
                lines.append(f"On day {day}, I {attr} the {word}.")
            else:
                lines.append(f"I {attr} the {word} on day {day}.")
            days.append(day); day += 1
    order=list(range(len(lines))); rng.shuffle(order)
    lines=[lines[i] for i in order]
    if RELATIONAL:
        d=rng.randint(2,8)
        q=f"How many items did I {attr} before day {d}? Answer:"
        return "Memory: " + " ".join(lines) + "\nQuestion: " + q, d
    q = f"How many times did I {attr} the {target_word}? Answer:"
    return "Memory: " + " ".join(lines) + "\nQuestion: " + q, target_form


def mentions(prompt):
    out, low = [], prompt.lower()
    for a, b in PAIRS:
        for w in {a, b}:
            start = 0
            while True:
                i = low.find(w, start)
                if i < 0:
                    break
                out.append((i, w)); start = i + 1
    return sorted(out)


def permute(prompt, rng):
    head, tail = prompt.split("\nQuestion:", 1)
    body = head[len("Memory: "):]
    matches = list(re.finditer(r"the (\w+)", body))
    words = [m.group(1) for m in matches]
    rng.shuffle(words)
    out, last = [], 0
    for m, w in zip(matches, words):
        out.append(body[last:m.start(1)]); out.append(w); last = m.end(1)
    out.append(body[last:])
    return "Memory: " + "".join(out) + "\nQuestion:" + tail


def main():
    t0 = time.time()
    torch.manual_seed(0); torch.set_num_threads(1)
    rng = random.Random(0)
    model, _ = load_arm(CKPT); model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hs = {}

    def hook(mod, inp, out):
        hs.setdefault("chunks", []).append((out[0] if isinstance(out, tuple) else out).detach().float())

    handle = model.blocks[-1].register_forward_hook(hook)

    raw = []
    while len(raw) < N:
        prompt, target = make_example(rng, TRAIN_PAIRS if len(raw) < int(N * .8) else TEST_PAIRS)
        if len(prompt.encode()) > L - 2:
            continue
        ms = mentions(prompt)
        if RELATIONAL:
            d = target
            labels = [1 if int(re.search(r"On day (\d+)", prompt[max(0,pos-40):pos]).group(1)) < d else 0 for pos, _ in ms]
        else:
            labels = [1 if w == target else 0 for _, w in ms]
        if sum(labels) < 1 or len(ms) < 6:
            continue
        pp = permute(prompt, rng)
        pm = mentions(pp)
        if RELATIONAL:
            pl = [1 if int(re.search(r"On day (\d+)", pp[max(0,pos-40):pos]).group(1)) < target else 0 for pos, _ in pm]
        else:
            pl = [1 if w == target else 0 for _, w in pm]
        raw.append((prompt, [p for p, _ in ms], labels, pp, [p for p, _ in pm], pl))
    print(f"generated {len(raw)} examples", flush=True)

    feats = []
    for start in range(0, len(raw), BATCH):
        chunk = raw[start:start + BATCH]
        prompts = [c[0] for c in chunk] + [c[3] for c in chunk]
        arr = torch.zeros(len(prompts), L, dtype=torch.long)
        for i, prompt in enumerate(prompts):
            b = torch.tensor([x for x in prompt.encode()])
            arr[i, :len(b)] = b
        hs["chunks"] = []
        with torch.no_grad():
            model(arr)
        H = torch.cat(hs["chunks"], dim=1)
        for i, c in enumerate(chunk):
            q = c[0].rindex("?", 0, c[0].index("Answer:"))
            sq = c[3].rindex("?", 0, c[3].index("Answer:"))
            feats.append({"orig": (H[i], q, c[1], c[2]), "perm": (H[len(chunk) + i], sq, c[4], c[5])})
        print(f"encoded {start+len(chunk)}/{len(raw)} {time.time()-t0:.0f}s", flush=True)
    handle.remove()

    split = int(len(feats) * .8)
    train, test = feats[:split], feats[split:]

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.A = nn.Parameter(torch.randn(D, R) * .02)
            self.B = nn.Parameter(torch.randn(R, D) * .02)

        def forward(self, H, qpos, positions):
            q = H[qpos] @ self.A
            K = H[torch.tensor(positions, dtype=torch.long)] @ self.B.T
            return K @ q

    head = Head(); opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    for epoch in range(40):
        order = list(range(len(train))); random.Random(epoch).shuffle(order)
        tot = 0.0
        for i in order:
            for view in ("orig", "perm"):  # permutation augmentation
                H, q, pos, lab = train[i][view]
                loss = F.binary_cross_entropy_with_logits(head(H, q, pos), torch.tensor(lab, dtype=torch.float))
                opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {tot/(2*len(train)):.4f}", flush=True)

    def probs(row, view):
        H, q, pos, lab = row[view]
        with torch.no_grad():
            return torch.sigmoid(head(H, q, pos)).numpy(), lab

    best_t, best_f1 = .5, -1
    for t in [i / 20 for i in range(1, 20)]:
        tp = fp = fn = 0
        for row in train:
            for view in ("orig", "perm"):
                pr, lab = probs(row, view); sel = pr >= t
                for s, y in zip(sel, lab):
                    tp += int(s and y); fp += int(s and not y); fn += int((not s) and y)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_t = f1, t

    def score(view):
        tp = fp = fn = exact = 0
        for row in test:
            pr, lab = probs(row, view); sel = pr >= best_t
            y = torch.tensor(lab).numpy()
            tp += int((sel & (y == 1)).sum()); fp += int((sel & (y == 0)).sum()); fn += int((~sel & (y == 1)).sum())
            exact += int(int(sel.sum()) == int(y.sum()))
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        return {"precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
                "count_exact": round(exact / len(test), 4)}

    res = {"n_train": len(train), "n_test": len(test), "threshold": best_t,
           "orig_test": score("orig"), "perm_test": score("perm"),
           "baselines": {"select_all_f1": .4, "first_two_f1": .4, "random_expected_f1": .2},
           "params": 2 * D * R, "elapsed_s": round(time.time() - t0, 1),
           "prereg": {"survive_if_perm_f1_ge": .60, "kill_if_perm_f1_lt": .45}}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
