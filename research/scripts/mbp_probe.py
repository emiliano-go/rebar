"""Pause tokens retested with the published recipe (Masked Boundary Pause, arXiv 2609.04489).

Our first probe inserted pause tokens at fixed 32/64-byte cadence and supervised them like ordinary
bytes: BPB 2.731 -> 2.740/2.804, no help. The published recipe that DOES work at 1B-8B is MBP:
pauses at reasoning-step boundaries with their LOSS MASKED - "masked pauses overwrite a
previously-learned distribution roughly 4x less at matched final adaptation". KJV verse boundaries
(newlines) are natural step boundaries for text.

2x2 to isolate which half of the recipe matters: (cadence vs verse boundary) x (masked vs unmasked),
plus the no-pause baseline. Same seed, steps, model. BPB counts real-byte predictions only, so the
masked runs are not rewarded for predicting pauses.
"""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np
import torch
from arch_rope import Net

T, B, LR = 256, 8, 6e-4
STEPS = int(os.environ.get("STEPS", "600"))
PAUSE, KPAUSE = 258, 4
KJV = os.path.join(HERE, "_paper/kjv.txt")

def augment(ids, mode):
    if mode == "none":
        return ids
    if mode == "cad64":
        n = (len(ids) // 64) * 64
        chunks = ids[:n].reshape(-1, 64)
        pauses = np.full((chunks.shape[0], 1), PAUSE, dtype=np.int64)
        return np.concatenate([chunks, pauses], axis=1).reshape(-1)
    if mode == "verse":
        nl = np.where(ids == 10)[0]
        out = np.empty(len(ids) + len(nl) * KPAUSE, dtype=np.int64)
        dst = last = 0
        for i in nl:
            seg = i + 1 - last
            out[dst:dst + seg] = ids[last:i + 1]
            dst += seg
            out[dst:dst + KPAUSE] = PAUSE
            dst += KPAUSE
            last = i + 1
        out[dst:] = ids[last:]
        return out

def run(mode, masked):
    torch.manual_seed(0)
    np.random.seed(0)
    rng = np.random.default_rng(0)
    raw = open(KJV, "rb").read()[:2_000_000]
    ids = np.array([b if b < 260 else 32 for b in raw], dtype=np.int64)
    aug = augment(ids, mode)
    aug = aug[: (len(aug) // T) * T]
    nt = len(aug) // T
    cut = int(0.95 * nt)
    tr = torch.from_numpy(aug[: cut * T].reshape(cut, T).copy())
    te = torch.from_numpy(aug[cut * T:].reshape(nt - cut, T).copy())
    m_ = Net(vocab=260, d=128, k_blocks=2, passes=4)
    opt = torch.optim.AdamW(m_.parameters(), lr=LR)
    for step in range(1, STEPS + 1):
        m_.train()
        x = tr[rng.integers(0, tr.shape[0], B)]
        lg = m_(x)
        lab = x[:, 1:].clone()
        if masked:
            lab[lab == PAUSE] = -100
        loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), lab.reshape(-1),
                                                 ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m_.parameters(), 1.0)
        opt.step()
    m_.eval()
    tot = n_ = totr = nr = 0
    with torch.no_grad():
        for i in range(0, min(te.shape[0], 32), 8):
            x = te[i:i + 8]
            lg = m_(x)
            lab = x[:, 1:].clone()
            if masked:
                lab[lab == PAUSE] = -100
            ls = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260), lab.reshape(-1),
                                                   ignore_index=-100, reduction="none")
            v = (lab.reshape(-1) != -100)            # supervised positions
            real = v & (lab.reshape(-1) != PAUSE)     # supervised AND target is a real byte
            tot += float(ls[v].sum())
            n_ += int(v.sum())
            totr += float(ls[real].sum())
            nr += int(real.sum())
    # bpb_all includes pause->pause predictions (trivial, deflates the number);
    # bpb_real is the honest metric: real bytes only. For masked runs they coincide.
    return {"bpb_all": round(tot / 0.6931471805599453 / n_, 3),
            "bpb_real": round(totr / 0.6931471805599453 / nr, 3)}

if __name__ == "__main__":
    print("MBP retest: pause tokens with masked loss at verse boundaries | d=128 2x4, %d steps" % STEPS, flush=True)
    out = {}
    for label, mode, masked in (("baseline", "none", False),
                                 ("cad64 | unmasked", "cad64", False),
                                 ("cad64 | masked", "cad64", True),
                                 ("verse  | unmasked", "verse", False),
                                 ("verse  | masked (MBP)", "verse", True)):
        t0 = time.perf_counter()
        bpb = run(mode, masked)
        out[label] = bpb
        print("  %-22s BPB %.3f   (%.0fs)" % (label, bpb, time.perf_counter() - t0), flush=True)
    import json
    json.dump(out, open("mbp_probe.json", "w"), indent=1)
    base = out["baseline"]
    print("\n  vs baseline: cad64 unmasked %+.3f | cad64 masked %+.3f | verse unmasked %+.3f | MBP %+.3f"
          % (out["cad64 | unmasked"] - base, out["cad64 | masked"] - base,
             out["verse  | unmasked"] - base, out["verse  | masked (MBP)"] - base), flush=True)
    print("MBP-DONE", flush=True)
