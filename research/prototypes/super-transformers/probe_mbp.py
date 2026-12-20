#!/usr/bin/env python3
"""How much of the second byte can a k=2 head recover from the first hidden state?

Collects final hidden states h_t on a text corpus, then trains small linear heads:
  - h_t -> b_{t+1}                    (sanity: should match the model's own head)
  - h_t -> b_{t+2}                    (unconditional second byte)
  - [h_t, emb(b_{t+1})] -> b_{t+2}     (conditioned second byte, the MBP-Byte form)
and compares them with the model's true one-step and two-step cross-entropy
(two-step needs a second forward on the extended context).

CPU only. Writes results/probe_mbp.json.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from loader import load_arm  # noqa: E402

CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"
RESULTS = os.path.join(HERE, "results")
DOCS = ["docs/architecture/model.md", "docs/architecture/decoder.md", "README.md", "core_py/routing.py"]


def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def ce(logits, target):
    return float(torch.log_softmax(logits, -1).gather(-1, target[:, None]).neg().mean())


def acc(logits, target):
    return float((logits.argmax(-1) == target).float().mean())


def sample_text(model, seed_text, n_bytes, temp=1.0):
    ids = ids_of(seed_text)
    out = []
    with torch.no_grad():
        for _ in range(n_bytes):
            o = model(ids)
            logits = (o[0] if isinstance(o, tuple) else o)[0, -1].float()
            probs = torch.softmax(logits / temp, -1)
            b = int(torch.multinomial(probs, 1))
            out.append(b)
            ids = torch.cat([ids, torch.tensor([[b]])], 1)
    return bytes(out).decode("utf-8", "replace")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    model, _ = load_arm(CKPT)
    model.eval()
    emb = model.emb.weight.detach().float()

    # In-distribution corpus: the model's own sampled text. Repo docs are
    # kept only as a clearly out-of-distribution comparison because the
    # intent-trained head is not calibrated there.
    corpus = ""
    for seed in ("add milk to my shopping list", "remind me to call the dentist", "list the files in the current directory"):
        corpus += sample_text(model, seed, 220, temp=1.0)

    hs, ids_all, logits_all = [], [], []
    for start in range(0, len(corpus) - 260, 200):
        text = corpus[start:start + 220]
        ids = ids_of(text)
        store = {}
        h = model.norm.register_forward_hook(lambda m, i, o, store=store: store.__setitem__("h", o.detach().float()))
        with torch.no_grad():
            out = model(ids)
        h.remove()
        logits = (out[0] if isinstance(out, tuple) else out)[0].float()
        hs.append(store["h"][0])
        ids_all.append(ids[0])
        logits_all.append(logits)

    H = torch.cat(hs, 0)[:-2]
    IDS = torch.cat(ids_all, 0)
    LOG = torch.cat(logits_all, 0)
    b1 = IDS[1:-1]
    b2 = IDS[2:]
    # true one-step / two-step distributions at the same anchor positions
    true1 = LOG[:-2]
    true2 = LOG[1:-1]
    n = H.shape[0]
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(n, generator=g)
    cut = int(n * 0.8)
    tr, te = perm[:cut], perm[cut:]

    def train_head(x, y, steps=400, lr=0.05, wd=1e-3):
        torch.manual_seed(0)
        W = torch.zeros(x.shape[1], 260, requires_grad=True)
        b = torch.zeros(260, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=lr)
        for _ in range(steps):
            idx = tr[torch.randint(0, len(tr), (512,), generator=g)]
            logits = x[idx] @ W + b
            loss = torch.log_softmax(logits, -1).gather(-1, y[idx][:, None]).neg().mean() + wd * (W ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = x[te] @ W + b
            return {"ce": ce(logits, y[te]), "acc": acc(logits, y[te])}

    e_b1 = emb[b1]
    report = {
        "n_positions": int(n),
        "true_one_step": {"ce": ce(true1[te], b1[te]), "acc": acc(true1[te], b1[te])},
        "true_two_step": {"ce": ce(true2[te], b2[te]), "acc": acc(true2[te], b2[te])},
        "head_first_byte": train_head(H, b1),
        "head_second_uncond": train_head(H, b2),
        "head_second_cond": train_head(torch.cat([H, e_b1], 1), b2),
        "baseline_unigram": {},
    }
    # unigram baseline over the training targets
    counts = torch.bincount(b2[tr], minlength=260).float() + 1.0
    uni = counts / counts.sum()
    report["baseline_unigram"] = {"ce": float(-torch.log(uni[b2[te]]).mean())}
    with open(os.path.join(RESULTS, "probe_mbp.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
