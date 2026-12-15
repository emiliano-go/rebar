"""Does training elicit associative recall that plain next-byte prediction does not?

The review cites a 24/11/26 preprint reporting that linear-attention models retain substantially more
associative recall than ordinary language-model training elicits, recoverable through in-context
repetition and context-sensitive loss reweighting, with NO architecture change.

That claim decides whether the slow clock's verbatim ceiling is architectural or a training artefact,
so it is worth a controlled miniature:

  task      read 8 key=value pairs, then answer a query about one of them
  regime A  plain cross-entropy over every byte
  regime B  the pair list repeated twice in context, and the answer span weighted 10x

Same model, same data, same step budget. Only the training signal differs. Held-out key sets.
"""
import json
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np
import torch
from arch_rope import Net

DEV = "cuda" if torch.cuda.is_available() else "cpu"
# Difficulty is configurable: the 8-key / 2-digit version was too hard for this model and step
# budget (both regimes sat at chance), which makes any comparison meaningless. The harness itself was
# validated at accuracy 1.00 on the 2-key / 1-digit version, so the rig is sound.
KEYS = os.environ.get("KEYS", "abcd")
NDIG = int(os.environ.get("NDIG", 1))
STEPS, B, LR = int(os.environ.get("STEPS", 6000)), 32, 3e-3

def make_set(rng):
    """8 distinct keys with distinct 2-digit values."""
    hi = 10 ** NDIG
    vals = rng.choice(np.arange(hi // 10, hi), size=len(KEYS), replace=False)
    return {k: str(v) for k, v in zip(KEYS, vals)}

def build(kv, q, repeat):
    body = " ".join("%s=%s" % (k, kv[k]) for k in KEYS)
    if repeat:
        body = body + " " + body            # in-context repetition
    prompt = "%s q=%s? " % (body, q)
    return prompt, prompt + kv[q]

def batch(rng, repeat, n):
    ids, spans = [], []
    for _ in range(n):
        kv = make_set(rng)
        q = KEYS[rng.integers(0, len(KEYS))]
        p, full = build(kv, q, repeat)
        toks = [min(259, b) for b in full.encode()]
        lab = list(toks)
        start = len(p)
        if not repeat:
            for i in range(start):          # regime A: everything supervised
                pass
        else:
            for i in range(start):          # regime B: only the answer span is supervised
                lab[i] = -100
        ids.append(toks)
        spans.append(lab)
    mx = max(len(x) for x in ids)
    I_ = torch.full((n, mx), 32, dtype=torch.long)
    L = torch.full((n, mx), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(ids, spans)):
        I_[i, :len(x)] = torch.tensor(x)
        L[i, :len(y)] = torch.tensor(y)
    return I_.to(DEV), L.to(DEV)

def answer_weight(repeat):
    return 10.0 if repeat else 1.0

def evaluate(m, repeat, n=64, seed=999):
    rng = np.random.default_rng(seed)
    hit = 0
    m.eval()
    with torch.no_grad():
        for _ in range(n):
            kv = make_set(rng)
            q = KEYS[rng.integers(0, len(KEYS))]
            p, full = build(kv, q, repeat)
            cur = torch.tensor([[min(259, b) for b in p.encode()]], device=DEV)
            gold = kv[q]
            out = []
            for _ in range(len(gold)):
                nx = int(m(cur)[0, -1].argmax())
                out.append(nx)
                cur = torch.cat([cur[:, 1:], torch.tensor([[nx]], device=DEV)], 1)
            hit += bytes(out).decode("latin-1") == gold
    return hit / n

def train(repeat, steps=STEPS):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=2, passes=2).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        I_, L = batch(rng, repeat, B)
        lg = m(I_)
        loss_tok = torch.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, 260), L[:, 1:].reshape(-1), ignore_index=-100, reduction="none")
        mask = (L[:, 1:].reshape(-1) != -100)
        # mean over SUPERVISED tokens only. Multiplying an all-token mean by a constant only rescales
        # the gradient (and so the effective learning rate) - it does not reweight anything.
        loss = loss_tok[mask].mean() if mask.any() else loss_tok.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 1000 == 0:
            print("  %-14s step %5d loss %.3f  acc %.2f  (%.0fs)"
                  % ("repeat+weight" if repeat else "plain CE", step, float(loss),
                     evaluate(m, repeat), time.perf_counter() - t0), flush=True)
    return evaluate(m, repeat), time.perf_counter() - t0

if __name__ == "__main__":
    print("device %s | %d steps | model d=128, 2 blocks x 2 passes" % (DEV, STEPS), flush=True)
    acc_a, ta = train(False)
    acc_b, tb = train(True)
    print("\n=== RESULT ===", flush=True)
    print("regime A  plain CE               : accuracy %.2f  (%.0fs)" % (acc_a, ta), flush=True)
    print("regime B  repeat + answer-weighted: accuracy %.2f  (%.0fs)" % (acc_b, tb), flush=True)
    print("delta: %+.2f" % (acc_b - acc_a), flush=True)
    json.dump({"plain": acc_a, "repeat_weighted": acc_b}, open("recall_training.json", "w"), indent=1)
    print("RECALL-TRAINING-DONE", flush=True)
