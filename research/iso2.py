"""Isolation test with the two levers the SNR formula predicts: wider keys + write stride.

    SNR ~ 1 / (c * sqrt(N))

Fewer writes (stride) raises it by sqrt(stride); longer keys lower c. Everything is the mean of
many trials with a standard error, because a single trial already produced two false findings here.
"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
import fwm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--window", type=int, default=48)
ap.add_argument("--stride", type=int, default=16)
ap.add_argument("--rank", type=int, default=128)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--filler", type=int, default=1000)
ap.add_argument("--cross_only", type=int, default=1)
ap.add_argument("--align", type=int, default=0)
ap.add_argument("--hard", type=int, default=0)
ap.add_argument("--exclude", type=int, default=0)
ap.add_argument("--bias", type=float, default=0.0)
ap.add_argument("--lookahead", type=int, default=2,
                help="MUST be >1 or the memory stores the cue's own value and no"
                     " retrieval of the following byte is possible at all")
ap.add_argument("--token_value", type=int, default=0)
a = ap.parse_args()

D, V, C = 64, 260, 32


def trial(seed):
    torch.manual_seed(seed)
    mem = fwm.FastWeightMemory(D, rank=a.rank, heads=a.heads, chunk=C, delta=True,
                               byte_key_width=a.window, byte_key_ortho=True,
                               write_stride=a.stride,
                               lookahead=a.lookahead,
                               token_value=a.token_value,
                               cross_only=bool(a.cross_only),
                               align_query=bool(a.align),
                               hard_read=bool(a.hard),
                               exclude_window=a.exclude,
                               distant_bias=a.bias).eval()
    with torch.no_grad():
        mem.out.weight.normal_(0, 0.05)
        mem.scale.fill_(1.0)
        cue = torch.randint(1, V, (1, a.window))
        code = torch.randint(1, V, (1, 8))
        filler = torch.randint(1, V, (1, a.filler))
        ids = torch.cat([cue, code, filler, cue], dim=1)
        x = torch.randn(1, ids.shape[1], D)
        r, _ = mem(x, ids=ids)
        at = r[0, -1]
        # The memory stores value(x[t+1]), NOT x[t+1] -- a random linear projection. Comparing
        # the read against the raw input made every previous isolation result meaningless: the
        # reference and the stored value were different objects.
        def stored(t):
            # The read is scale * out(read); the stored value is v(t). The reference must pass
            # through the SAME out projection or the two vectors live in different spaces.
            if a.token_value:
                vf = mem.tok_emb(ids[:, t:t + 1]).reshape(1, -1)
            else:
                src = [x[:, t:t + 1]]
                for j in range(1, mem.lookahead):
                    src.append(x[:, t + j:t + j + 1])
                vf = mem.value(torch.cat(src, dim=-1)).reshape(1, -1)
            return mem.out(vf)[0]
        # The query's key is the 16-byte window ENDING at the cue's last byte, i.e. position
        # a.window-1. The association stored there is v(a.window-1), which by lookahead carries
        # x[a.window] -- the first answer byte. Previous versions indexed window+1 and compared
        # against the wrong stored value.
        want = stored(a.window - 1)
        other = stored(a.window + 4)
        c = float(torch.nn.functional.cosine_similarity(at, want, dim=0))
        o = float(torch.nn.functional.cosine_similarity(at, other, dim=0))
    return c, o


cs, os_ = [], []
for i in range(a.n):
    c, o = trial(5000 + i)
    cs.append(c); os_.append(o)
cs = torch.tensor(cs); os_ = torch.tensor(os_)
g = cs - os_
print("window=%d stride=%d rank=%d filler=%d | cos(ans)=%+.4f+-%.4f cos(other)=%+.4f gap=%+.4f+-%.4f (z=%.1f)"
      % (a.window, a.stride, a.rank, a.filler,
         float(cs.mean()), float(cs.std() / a.n ** 0.5),
         float(os_.mean()),
         float(g.mean()), float(g.std() / a.n ** 0.5),
         float(g.mean() / max(1e-9, g.std() / a.n ** 0.5))))
