"""Thinking-while-reading probes at d=128 (CPU), 600 steps per config.

1. PAUSE TOKENS: compute-only tokens between chunks. They carry zero information about the
   text, so any BPB change is pure ingestion-time thinking. The first attempt died silently
   with the machine loaded; this is the relaunch.
2. ANTICIPATION HEAD: an auxiliary head predicts the byte 8 places ahead while reading.
   If thinking AHEAD helps the next-byte task, main-task BPB drops at equal steps against
   the same-seed baseline.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np
import torch
import torch.nn as nn
from arch_rope import Net

T, B, LR = 256, 8, 6e-4
STEPS = int(os.environ.get("STEPS", "600"))
PAUSE = 258
KJV = os.path.join(HERE, "_paper/kjv.txt")

def corpus():
    raw = open(KJV, "rb").read()[:2_000_000]
    t = torch.tensor([b if b < 256 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[:n].view(-1, T)
    cut = int(0.95 * t.shape[0])
    return t[:cut], t[cut:]

def make_pair(ids, every):
    rows, labs = [], []
    for r in ids:
        if every is None:
            rows.append(r)
            labs.append(r.clone())
        else:
            parts = []
            for i in range(0, r.numel(), every):
                parts.append(r[i:i + every])
                if i + every < r.numel():
                    parts.append(torch.tensor([PAUSE]))
            row = torch.cat(parts)
            lab = row.clone()
            lab[row == PAUSE] = -100
            rows.append(row)
            labs.append(lab)
    L = max(len(x) for x in rows)
    I_ = torch.full((len(rows), L), 32, dtype=torch.long)
    La = torch.full((len(rows), L), -100, dtype=torch.long)
    for j, (x, y) in enumerate(zip(rows, labs)):
        I_[j, :len(x)] = x
        La[j, :len(y)] = y
    return I_, La

class AntNet(nn.Module):
    """arch_rope Net plus an anticipation head: hidden state at t predicts byte at t+8."""
    def __init__(self):
        super().__init__()
        self.base = Net(vocab=260, d=128, k_blocks=2, passes=4)
        self.ant = nn.Linear(128, 260)

    def forward(self, ids):
        h = self.base(ids, hidden=True)
        main = torch.nn.functional.linear(h, self.base.emb.weight)
        return main, self.ant(h)

def eval_bpb(model, te, every, anticipate=False):
    model.eval()
    tot = n = 0
    with torch.no_grad():
        for i in range(0, min(te.shape[0], 32), 8):
            I_, La = make_pair(te[i:i + 8], every)
            out = model(I_)
            lg = out[0] if anticipate else out
            mask = La[:, 1:].reshape(-1) != -100
            lt = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260),
                                                    La[:, 1:].reshape(-1), reduction="none")
            tot += float(lt[mask].sum())
            n += int(mask.sum())
    return tot / 0.6931471805599453 / n

def train(model, tr, every, anticipate):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    for step in range(1, STEPS + 1):
        model.train()
        ids = tr[rng.integers(0, tr.shape[0], B)]
        I_, La = make_pair(ids, every)
        if anticipate:
            main, aux = model(I_)
            lm = torch.nn.functional.cross_entropy(main[:, :-1].reshape(-1, 260),
                                                    La[:, 1:].reshape(-1), ignore_index=-100)
            la = torch.nn.functional.cross_entropy(aux[:, :-8].reshape(-1, 260),
                                                    I_[:, 8:].reshape(-1), ignore_index=32)
            loss = lm + 0.5 * la
        else:
            lg = model(I_)
            loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260),
                                                      La[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model

if __name__ == "__main__":
    tr, te = corpus()
    print("thinking probes: %d steps per config, d=128, 2 blocks x 4 passes" % STEPS, flush=True)
    res = {}
    base = train(Net(vocab=260, d=128, k_blocks=2, passes=4), tr, None, False)
    res["baseline"] = eval_bpb(base, te, None)
    print("  baseline            BPB %.3f" % res["baseline"], flush=True)
    for every in (64, 32):
        m = train(Net(vocab=260, d=128, k_blocks=2, passes=4), tr, every, False)
        res["pause_%d" % every] = eval_bpb(m, te, every)
        print("  pause every %-3d     BPB %.3f" % (every, res["pause_%d" % every]), flush=True)
    am = train(AntNet(), tr, None, True)
    res["anticipate_8"] = eval_bpb(am, te, None, True)
    print("  anticipation t+8    BPB %.3f" % res["anticipate_8"], flush=True)
    print("\n  pause effect  : %+.3f  (thinking between the words)" % (res["pause_64"] - res["baseline"]), flush=True)
    print("  anticipation  : %+.3f  (thinking ahead while reading)" % (res["anticipate_8"] - res["baseline"]), flush=True)
    import json
    json.dump(res, open("think_probe.json", "w"), indent=1)
    print("THINK-PROBE-DONE", flush=True)
