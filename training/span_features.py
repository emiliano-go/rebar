"""Run the frozen 2k trunk once per query/evidence pair and return what the
span reader consumes: normed hidden states, per-byte log-probabilities, and
the coordinates that map evidence characters back to trunk positions.

The trunk is frozen here in the strongest sense: this module never builds an
optimizer, never enables gradients, and the returned arrays are detached. The
only trainable thing in the reader is the head, and it never sees the trunk's
graph.

The 2k arm is a byte model with a 2,048-byte attention window, so the input is
one sequence `BOS query newline evidence`, capped to fit. A cap that silently
cut the middle out of the evidence would make the gold span unlocatable, so
the caller passes the evidence it wants read; this module only refuses to
exceed the window and truncates the tail, reporting the truncation.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (os.path.join(ROOT, "model"), os.path.join(ROOT, "organ"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import span_reader  # noqa: E402

BOS = 256
NEWLINE = 10


def load_trunk(ckpt, device="cuda"):
    """The frozen arm, in eval mode with gradients off."""
    import torch
    from loader import load_arm
    model, _ck = load_arm(ckpt, device=device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def encode(model, query, evidence, max_bytes=None):
    """One trunk pass; returns the reader's inputs and the evidence actually read.

    Keys: hidden (T, d) float32, byte_lp (T,) float32 (log-prob of the byte at
    that position; position 0 unused), q_slice (a, b), ev_start, evidence,
    truncated (bytes dropped from the tail).
    """
    import torch

    qb = query.encode("utf-8")
    eb = evidence.encode("utf-8")
    budget = int(max_bytes or getattr(model, "window", 2048) or 2048) - 2
    truncated = 0
    if len(qb) + 1 + len(eb) > budget:
        keep = max(0, budget - len(qb) - 1)
        truncated = len(eb) - keep
        eb = eb[:keep]
        evidence = eb.decode("utf-8", "ignore")
        eb = evidence.encode("utf-8")
    ids = torch.tensor([[BOS] + list(qb) + [NEWLINE] + list(eb)],
                       dtype=torch.long, device=next(model.parameters()).device)
    with torch.no_grad():
        logits, _bank, hidden = model(ids, return_hidden=True)
        lp = torch.log_softmax(logits.float(), dim=-1)
        target = ids[0, 1:]
        blp = torch.zeros(ids.shape[1], dtype=torch.float32, device=ids.device)
        blp[1:] = lp[0, :-1].gather(1, target[:, None]).squeeze(1)
    return {
        "hidden": hidden[0].float().cpu().numpy(),
        "byte_lp": blp.cpu().numpy(),
        "q_slice": (1, 1 + len(qb)),
        "ev_start": 1 + len(qb) + 1,
        "evidence": evidence,
        "truncated": truncated,
    }
