"""Shared harness for the SGAT-Pool validation on the shipped Rebar arm.

CPU only. Loads the shipped 3.08M intent arm through model/loader.py, builds a
real intent corpus from the repository's own generator output, and reimplements
the shipped SharedPool arithmetic exactly (fp32) so a single expert, or the
whole pool at one layer, can be ablated without mutating the weights.

Every measurement script in this directory imports from here, so the baseline
probe and the SGAT prototype see the same bytes, the same model and the same
pool math.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
MODEL_DIR = os.path.join(WT, "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

from loader import load_arm  # noqa: E402

#: The shipped 3.08M intent arm (3,079,826 params). Read from the main
#: checkout: models/ is a release asset, not a tracked file.
CKPT = "/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt"

#: Real intent rows written by training/intent_data.py.
CORPUS_DIR = "/data/agent-work/tmp/intent-corpus"

SEQ = 128          # the arm's window; one chunk is one forward
N_LAYERS = 8
D = 128

#: The five probe texts used by the super-transformers baseline probe.
PROBE_TEXTS = [
    "add milk to my shopping list",
    "remind me to call the dentist on friday at 3pm",
    "list the files in the current directory and show their sizes",
    "the quick brown fox jumps over the lazy dog while the sun sets slowly",
    "please translate this sentence into spanish and send it to maria",
]


def load_model():
    # This host runs other agents' jobs at the same time; OpenMP spinning on
    # tiny 128-wide matmuls made 8 threads ~45x slower than one (measured:
    # 0.44s at 1 thread vs 19.7s at 8 for one B=2 T=128 forward).
    torch.set_num_threads(1)
    model, ck = load_arm(CKPT)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


def load_text(split="val", limit_bytes=None):
    """Raw corpus text: val is the frozen intent battery, train is canonical
    turns plus repository prose (see make_corpus.py)."""
    path = os.path.join(CORPUS_DIR, "%s.txt" % split)
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if limit_bytes:
        text = text[:limit_bytes]
    return text


def encode_text(text):
    return torch.tensor(list(text.encode()), dtype=torch.long)


def chunk_stream(stream, seq=SEQ):
    """(n, seq) input ids and (n, seq) next-byte targets, no padding."""
    n = len(stream) // (seq + 1)
    if n == 0:
        return torch.empty(0, seq, dtype=torch.long), torch.empty(0, seq, dtype=torch.long)
    body = stream[: n * (seq + 1)].view(n, seq + 1)
    return body[:, :seq], body[:, 1:]


# ---------------------------------------------------------------------------
# Shipped SharedPool arithmetic, fp32, exactly as model/v2.py forward does it
# ---------------------------------------------------------------------------

def expert_out(pool, e, x):
    hh = x @ pool.w1[e]
    half = hh.shape[-1] // 2
    act = F.silu(hh[..., :half]) * hh[..., half:]
    return act @ pool.w2[e]


def pool_weights(pool, layer, x):
    xf = x.float()
    probs = torch.softmax(pool.routers[layer](xf), dim=-1)
    topv, topi = probs.topk(pool.k, dim=-1)
    topv = topv / topv.sum(-1, keepdim=True)
    return probs, topv, topi


def pool_out(pool, layer, x, ablate=()):
    """The shipped pool output with the experts in `ablate` removed."""
    _, topv, topi = pool_weights(pool, layer, x)
    out = torch.zeros_like(x)
    for e in range(pool.e):
        if e in ablate:
            continue
        w_e = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
        out = out + w_e * expert_out(pool, e, x)
    return out


def logits_of(model, ids):
    with torch.no_grad():
        out = model(ids)
    return (out[0] if isinstance(out, tuple) else out).float()


def kl_rows(p, q):
    """Per-position KL(p || q) in nats, mean over positions."""
    lp = torch.log_softmax(p, -1)
    lq = torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())


def ce_rows(logits, target):
    return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                target.reshape(-1)))


def entropy_nats(probs):
    p = probs.clamp_min(1e-12)
    return float(-(p * p.log()).sum(-1).mean().detach())


def save_json(name, obj):
    path = os.path.join(HERE, "results", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)
    return path
