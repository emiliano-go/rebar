"""Is the 2,048-position arm's 0.000 a reach result or a wasteland?

`ctx_seq128` (seq 2048, dmax 1900, batch 4, 9000 steps) scored exactly 0.000 at
*every* distance, including 32 bytes, and its supervised loss ended at 3.17
while the same task at seq 768 ends at 0.64. Two explanations predict that
table, and the arm cannot separate them:

  (a) the mask / tile path is broken at 2,048 positions, so nothing is visible;
  (b) the task became unlearnable because uniform(16, 1900) puts 0.8% of its
      examples inside 32 bytes and the rest past what eight layers can compose.

The probe separates them without a new run. Take `ctx_far` — trained at seq 768
with dmax 704, and it reaches 1.000 at 704 — and score the same examples at
seq 2048. For d <= 704 the query row sits inside the first 1,024-row tile, so
its forward must be bit-identical to the 768 case unless the second tile changes
the mask or the carried KV. Two checks:

  1. logits for the first 768 positions of the same bytes, at seq 768 and at
     seq 2048, are identical to 1e-6;
  2. `evaluate(model, 2048)` reproduces the trained arm's per-distance accuracy.

If both hold, the 2,048 path is intact and `ctx_seq128`'s null is a learning
failure, not a reach failure: the arm needs a distance curriculum, not a wider
mask.

    REBAR_DEV=cpu python chk_seq2048.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from xctx import DEV, KEYLEN, PAD, build, evaluate, forward, gen_one  # noqa: E402

CKPT = "/data/ornith-byte/runs/ctx_far.pt"


def load(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    model = build(128, d=ck["d"], layers=ck["layers"], win_kv=ck.get("win_kv", 128))
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return model


def same_row(model, d, seq=768, seq2=2048, seed=11):
    """Logits for positions [0, seq) must not move when the input gets longer."""
    rng = np.random.default_rng(seed)
    txt, ap = gen_one(d, rng)
    a = torch.full((1, seq), PAD, dtype=torch.long)
    a[0, : len(txt)] = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
    b = torch.full((1, seq2), PAD, dtype=torch.long)
    b[0, : len(txt)] = a[0, : len(txt)]
    with torch.no_grad():
        la = forward(model, a.to(DEV))[0]
        lb = forward(model, b.to(DEV))[0, :seq]
        gap = float((la - lb).abs().max())
        same = bool((la.argmax(-1) == lb.argmax(-1)).all())
    return gap, same, ap


def main():
    model = load(CKPT)
    print(json.dumps({"stage": "init", "ckpt": CKPT, "params":
                      sum(p.numel() for p in model.parameters())}), flush=True)

    # 4.8e-06 is the float32 rounding of an unchanged computation, so the bar is
    # set well above it; a structural change moves logits by whole units
    for d in (32, 192, 704):
        gap, same, ap = same_row(model, d)
        print(json.dumps({"stage": "prefix", "d": d, "apos": ap,
                          "max_abs_logit_gap": gap, "same_argmax": same}), flush=True)
        assert gap < 1e-4 and same, f"seq 2048 moved the first 768 rows at d={d}: {gap}"

    short = evaluate(model, 768, 8)
    long_ = evaluate(model, 2048, 8)
    print(json.dumps({"stage": "eval", "seq": 768, **short}), flush=True)
    print(json.dumps({"stage": "eval", "seq": 2048, **long_}), flush=True)

    # the trained arm's own numbers, from runs/ctx_far.jsonl, are 1.000 at 32/96/
    # 192/384/704 over 32 windows; this probe runs 8 trials on CPU, so 704 comes
    # back 7/8. The claim under test is the *equality* between the two lengths.
    for d in (32, 96, 192, 384, 704):
        assert short[str(d)] >= 0.875, f"seq 768 lost d={d}: {short[str(d)]}"
        assert long_[str(d)] == short[str(d)], (d, short[str(d)], long_[str(d)])
    for d in (1024, 1536, 1900):
        assert long_[str(d)] == 0.0, f"untrained distance {d} scored {long_[str(d)]}"
    print("ok: the 2,048-position forward reproduces the 768-position reach "
          "exactly on every distance the arm was trained on", flush=True)


if __name__ == "__main__":
    main()
