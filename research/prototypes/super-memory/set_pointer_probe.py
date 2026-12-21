#!/usr/bin/env python3
"""Set-pointer cardinality probe: select ALL mentions of an entity, count them.

Follow-up to the single-pointer PPD probe (which reached .6625 held-out top-1,
below the .70 bar). The answer object here is a *set* of pointed mentions, and
the answer is its cardinality. This is a different mechanism from ranking one
mention: it tests whether the frozen hidden state supports set selection and
whether the count is then exact.

Synthetic, CPU only, no LongMemEval, no product code.
Writes set-pointer-probe.json.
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
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/set-pointer-probe.json")
D, R, L, BATCH = 128, 128, 320, 16
N = int(os.environ.get("N", "800"))
CONTROL = os.environ.get("CONTROL") == "1"

PAIRS = [("bike", "bicycle"), ("lamp", "light"), ("kettle", "teapot"), ("couch", "sofa"),
         ("phone", "mobile"), ("jacket", "coat"), ("mug", "cup"), ("plant", "fern"),
         ("desk", "table"), ("camera", "camera"), ("guitar", "guitar"), ("printer", "printer"),
         ("sketch", "drawing"), ("notebook", "journal"), ("headphones", "earphones"),
         ("sneakers", "trainers"), ("backpack", "rucksack"), ("watch", "timepiece")]
ATTRS = ["used", "cleaned", "fixed", "packed", "moved", "painted"]


def make_example(rng):
    n = rng.randint(3, 6)
    chosen = rng.sample(PAIRS, n)
    attr = rng.choice(ATTRS)
    target_i = rng.randrange(n)
    target_word, target_syn = chosen[target_i]
    n_target = rng.randint(1, 3)
    lines = []
    day = 1
    for i, (a, b) in enumerate(chosen):
        reps = n_target if i == target_i else rng.randint(1, 2)
        for _ in range(reps):
            word = b if i == target_i else a
            lines.append(f"I {attr} the {word} on day {day}.")
            day += 1
    rng.shuffle(lines)
    q = f"How many times did I {attr} the {target_word}? Answer:"
    prompt = "Memory: " + " ".join(lines) + "\nQuestion: " + q
    return prompt, target_syn


def shuffle_entities(prompt, rng):
    """Permute the entity words across memory sentences, keeping positions."""
    head, tail = prompt.split("\nQuestion:", 1)
    lines = head[len("Memory: "):].split(" ")
    # rebuild by sentence: each sentence is "I attr the word on day d."
    import re
    sents = re.findall(r"I \w+ the \w+ on day \d+\.", head)
    words = [re.search(r"the (\w+)", x).group(1) for x in sents]
    rng.shuffle(words)
    new = [re.sub(r"the \w+", "the " + w, x, count=1) for x, w in zip(sents, words)]
    return "Memory: " + " ".join(new) + "\nQuestion:" + tail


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


def main():
    t0 = time.time()
    torch.manual_seed(0)
    torch.set_num_threads(1)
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
        prompt, target = make_example(rng)
        if len(prompt.encode()) > L - 2:
            continue
        ms = mentions(prompt)
        labels = [1 if w == target else 0 for _, w in ms]
        if sum(labels) < 1 or len(ms) < 4:
            continue
        if CONTROL:
            sp = shuffle_entities(prompt, rng)
            sm = mentions(sp)
            sl = [1 if w == target else 0 for _, w in sm]
            raw.append((prompt, [p for p, _ in ms], labels, sp, [p for p, _ in sm], sl))
        else:
            raw.append((prompt, [p for p, _ in ms], labels))
    print(f"generated {len(raw)} examples", flush=True)

    feats = []
    for start in range(0, len(raw), BATCH):
        chunk = raw[start:start + BATCH]
        prompts = [c[0] for c in chunk] + ([c[3] for c in chunk] if CONTROL else [])
        arr = torch.zeros(len(prompts), L, dtype=torch.long)
        for i, prompt in enumerate(prompts):
            b = torch.tensor([x for x in prompt.encode()])
            arr[i, :len(b)] = b
        hs["chunks"] = []
        with torch.no_grad():
            model(arr)
        H = torch.cat(hs["chunks"], dim=1)
        for i, c in enumerate(chunk):
            prompt, positions, labels = c[:3]
            qpos = prompt.rindex("?", 0, prompt.index("Answer:"))
            feats.append((H[i], qpos, positions, labels, None, None))
            if CONTROL:
                sp, spos, slab = c[3:]
                sq = sp.rindex("?", 0, sp.index("Answer:"))
                feats[-1] = (H[i], qpos, positions, labels, (H[len(chunk)+i], sq, spos), slab)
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
            K = H[torch.tensor(positions)] @ self.B.T
            return K @ q

    head = Head(); opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    for epoch in range(40):
        order = list(range(len(train))); random.Random(epoch).shuffle(order)
        tot = 0.0
        for i in order:
            H, qpos, positions, labels = train[i][:4]
            logits = head(H, qpos, positions)
            loss = F.binary_cross_entropy_with_logits(logits, torch.tensor(labels, dtype=torch.float))
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {tot/len(train):.4f}", flush=True)

    # threshold tuned on train by set F1
    def probs(row, which="normal"):
        if which == "normal":
            H, qpos, positions, labels = row[:4]
        else:
            H, qpos, positions = row[4]
            labels = row[5]
        with torch.no_grad():
            return torch.sigmoid(head(H, qpos, positions)).numpy(), labels

    best_t, best_f1 = .5, -1
    for t in [i / 20 for i in range(1, 20)]:
        tp = fp = fn = 0
        for row in train:
            pr, labels = probs(row)
            sel = pr >= t
            for s, y in zip(sel, labels):
                tp += int(s and y); fp += int(s and not y); fn += int((not s) and y)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    def score(rows, which):
        tp = fp = fn = exact = 0
        for row in rows:
            pr, labels = probs(row, which)
            sel = pr >= best_t
            y = torch.tensor(labels).numpy()
            tp += int((sel & (y == 1)).sum()); fp += int((sel & (y == 0)).sum()); fn += int((~sel & (y == 1)).sum())
            exact += int(int(sel.sum()) == int(y.sum()))
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        return {"precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
                "count_exact": round(exact / len(rows), 4)}
    normal = score(test, "normal")
    res = {"n_train": len(train), "n_test": len(test), "threshold": best_t,
           "normal": normal, "params": 2 * D * R, "elapsed_s": round(time.time() - t0, 1)}
    if CONTROL:
        res["shuffled"] = score(test, "shuffled")
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
