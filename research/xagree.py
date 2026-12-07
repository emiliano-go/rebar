"""Can any cheap draft be right often enough? Agreement, not acceptance.

§98 says 2,000 B/s needs about 3.5 accepted bytes per 64-row call, which is a
draft that matches the target's own argmax on roughly 78 % of bytes. No draft
available without a second checkpoint comes close: they all accept the one free
byte and nothing after it.

So the question that decides element 2 is whether a cheap predictor can match
the target's argmax at all on real bytes. This measures the cheapest predictors
there are, none of them trained: the target's own stack truncated to the first
L layers, and the trivial drafts as controls. Agreement is scored against the
target's argmax at every position, teacher-forced on the same bytes, so nothing
depends on how a loop is written.

The number to read is ``agrees`` and ``E_acc``: ``agrees`` is the per-byte match
rate, ``E_acc`` is the accepted prefix a 64-wide round would emit given that
rate in this exact position sequence. A predictor that reads 0.78 with E_acc
near 3.5 is worth distilling; one at 0.3 is not, whatever its loss.
"""
import argparse
import json
import os

import torch

from kvcache import Stepper, visible_from, band_end


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from say import build
    return build(ck, dev)


class Trunc(torch.nn.Module):
    """The same weights, unembedded through only the first L blocks.

    Not a model that was trained: the residual scale of an 8-layer stack does
    not hold at L=2, so its logits are off. It is used only as a predictor of
    the full stack's argmax, which is what a drafter has to be.
    """

    def __init__(self, m, L: int):
        super().__init__()
        self.blocks = m.blocks[:L]
        self.emb = m.emb
        self.norm = m.norm
        self.tile = int(getattr(m, "tile", 1024))


def argmax_stream(m, ids, dev, keep=256):
    """Target argmax at every position, teacher-forced on ids."""
    with torch.no_grad():
        st = Stepper(m, keep=keep)
        lg = st.chunk(ids)
    return lg[0].argmax(-1).tolist(), lg


def top1_prob(lg):
    p = torch.softmax(lg.float(), dim=-1).max(-1).values
    return float(p.mean()), float(p.min())


def agrees_with(m, pred, ids, dev, keep=256):
    """Predictor argmax at every position, same carried geometry as the target."""
    with torch.no_grad():
        st = Stepper(m, keep=keep)
        lg = st.chunk(ids)
    got = lg[0].argmax(-1).tolist()
    n = min(len(got), len(pred))
    hit = sum(int(g == p) for g, p in zip(got[:n], pred[:n]))
    return got, hit / n


def expect_acc(pred, tgt, k=64, upto=None):
    """Accepted prefix of a 64-wide round, positions where pred agrees with tgt.

    A round drafts the predictor's own argmax chain from each position and
    accepts while it still equals the target's chain, so the run length is what
    one call would emit. Averaged over positions, this is E_acc.
    """
    n = len(tgt) if upto is None else min(upto, len(tgt))
    runs = []
    for i in range(n):
        r = 0
        while r < k and i + r < n and pred[i + r] == tgt[i + r]:
            r += 1
        runs.append(r)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--heads", default="file:xcode.py,file:report.md")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--keep", type=int, default=256)
    ap.add_argument("--layers", default="2,4,6")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    m = load(a.ckpt, dev)
    sink = open(a.out, "w") if a.out else None

    def emit(obj):
        line = json.dumps(obj)
        print(line, flush=True)
        if sink:
            sink.write(line + "\n")

    emit({"event": "loaded", "dev": dev, "layers": len(m.blocks),
          "params": sum(p.numel() for p in m.parameters())})

    for spec in a.heads.split(","):
        path = spec[5:]
        with open(path, "rb") as f:
            f.seek(a.ctx // 2)
            raw = f.read(a.ctx)
        ids = torch.tensor([[b for b in raw]], device=dev)
        tgt, lg = argmax_stream(m, ids, dev, keep=a.keep)
        p_mean, p_min = top1_prob(lg)
        emit({"event": "target", "head": spec, "n": len(tgt),
              "top1_prob_mean": round(p_mean, 4), "top1_prob_min": round(p_min, 4)})

        # Trivial predictors, the same ones §98 filled a draft with. They are the
        # control: if a truncated stack cannot beat "repeat the previous byte",
        # there is nothing to distil.
        prev = ids[0].tolist()
        ctrl = {
            "copy_prev": [prev[i - 1] if i else prev[0] for i in range(len(tgt))],
            "zeros": [0] * len(tgt),
        }
        for name, pred in ctrl.items():
            runs = expect_acc(pred, tgt)
            emit({"event": "control", "head": spec, "draft": name,
                  "agrees": round(sum(a1 == b for a1, b in zip(pred, tgt)) / len(tgt), 4),
                  "E_acc": round(sum(runs) / len(runs), 4),
                  "max_run": max(runs)})

        for L in [int(x) for x in a.layers.split(",")]:
            tm = Trunc(m, L).to(dev).eval()
            got, agrees = agrees_with(tm, tgt, ids, dev, keep=a.keep)
            runs = expect_acc(got, tgt)
            emit({"event": "trunc", "head": spec, "L": L,
                  "agrees": round(agrees, 4),
                  "E_acc": round(sum(runs) / len(runs), 4),
                  "max_run": max(runs),
                  "run_hist": {str(v): runs.count(v) for v in sorted(set(runs))}})

    if sink:
        sink.close()


if __name__ == "__main__":
    main()
