"""Shared harness for the Memory-First validation on the shipped Rebar arm.

CPU only, one thread. The arm is the real 3.08M intent checkpoint; the text is
the repository's own intent corpus (train = canonical turns + messy variants +
repository prose, val = the frozen 188-item paraphrase battery, held out).

Nothing here edits the model, the trainer or the scorer: the memory is a
separate module that reads the model's logits (or is injected through block
forward hooks), so the shipped forward stays bit-identical when the memory is
off.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
MODEL_DIR = os.path.join(WT, "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from loader import load_arm  # noqa: E402

#: The shipped 3.08M intent arm. models/ is a release asset, not tracked, so
#: it is read from the main checkout.
CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"

#: Real intent rows written by training/intent_data.py (see meta.json).
CORPUS_DIR = "/data/agent-work/tmp/intent-corpus"

SEQ = 128          # the arm's window
D = 128
N_LAYERS = 8
VOCAB = 260
TILE = 64


def load_model():
    # The host runs sibling agents' jobs; OpenMP spinning on tiny 128-wide
    # matmuls made 8 threads ~45x slower than one in the SGAT test.
    torch.set_num_threads(1)
    model, ck = load_arm(CKPT)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


def load_text(split):
    with open(os.path.join(CORPUS_DIR, "%s.txt" % split), encoding="utf-8") as fh:
        return fh.read()


def encode(text):
    return torch.tensor(list(text.encode()), dtype=torch.long)


def chunks(stream, seq=SEQ):
    """(n, seq) inputs and (n, seq) next-byte targets, no padding."""
    n = len(stream) // (seq + 1)
    if n == 0:
        return (torch.empty(0, seq, dtype=torch.long),
                torch.empty(0, seq, dtype=torch.long))
    body = stream[: n * (seq + 1)].view(n, seq + 1)
    return body[:, :seq], body[:, 1:]


@torch.no_grad()
def logits_for(model, ids):
    out = model(ids)
    return (out[0] if isinstance(out, tuple) else out).float()


@torch.no_grad()
def bpb(model, stream, seq=SEQ, batch=8):
    """Bits per byte of the arm on `stream` (teacher forced, no padding)."""
    xs, ys = chunks(stream, seq)
    total, n = 0.0, 0
    for i in range(0, len(xs), batch):
        lg = logits_for(model, xs[i:i + batch])
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ys[i:i + batch].reshape(-1),
                            reduction="sum")
        total += float(ce)
        n += ys[i:i + batch].numel()
    return total / max(n, 1) / torch.log(torch.tensor(2.0)).item()


@torch.no_grad()
def per_byte_ce(model, stream, seq=SEQ, batch=8):
    """Per-position CE (nats) and targets, for paired comparisons."""
    xs, ys = chunks(stream, seq)
    ces = []
    for i in range(0, len(xs), batch):
        lg = logits_for(model, xs[i:i + batch])
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                            ys[i:i + batch].reshape(-1), reduction="none")
        ces.append(ce)
    return torch.cat(ces), ys.reshape(-1)


def timed(fn, repeats=3):
    """Median wall seconds of `fn` over `repeats` runs."""
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def save_json(name, obj):
    path = os.path.join(HERE, "results", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)
    return path
