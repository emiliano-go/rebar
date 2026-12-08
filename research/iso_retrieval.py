"""Does the ORGAN retrieve, with no language model in the way? 100 trials, averaged.

Every training run plateaus at loss ~2.5 with 0 exact, whatever the value type, key type or
training length. That could be the graft or the trunk. This removes the trunk entirely.

A single trial is meaningless here: the first version of this file reported +0.258 and then -0.36
for the same configuration because one random draw was doing the talking. Everything below is the
mean over `--n` independent draws with a standard error.
"""
import argparse
import sys

import torch

sys.path.insert(0, ".")
import fwm

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()

D, R, H, C, W = 64, 64, 4, 32, 16
V = 260


def trial(byte_key, token_value, center, seed):
    torch.manual_seed(seed)
    mem = fwm.FastWeightMemory(D, rank=R, heads=H, chunk=C, delta=True,
                               byte_key_width=W if byte_key else 0,
                               token_value=1 if token_value else 0,
                               byte_key_center=center).eval()
    with torch.no_grad():
        mem.out.weight.normal_(0, 0.05)
        mem.scale.fill_(1.0)
        cue = torch.randint(1, V, (1, W))
        code = torch.randint(1, V, (1, 8))
        filler = torch.randint(1, V, (1, 300))
        ids = torch.cat([cue, code, filler, cue], dim=1)
        x = torch.randn(1, ids.shape[1], D)
        r, _ = mem(x, ids=ids)
        parts = mem.last_parts
        at_query = r[0, -1]
        if token_value:
            want = mem.tok_emb(code[0, 0])
            other = mem.tok_emb(code[0, 4])
        else:
            want = x[0, W + 1]
            other = x[0, W + 5]
        def flat(t):
            # (B,H,T,head_dim) -> (B,T,d)
            return t.transpose(1, 2).reshape(t.shape[0], t.shape[2], -1)

        def cs_(t):
            return float(torch.nn.functional.cosine_similarity(flat(t)[0, -1], want, dim=0))

        def co_(t):
            return float(torch.nn.functional.cosine_similarity(flat(t)[0, -1], other, dim=0))
        cos = float(torch.nn.functional.cosine_similarity(at_query, want, dim=0))
        cos_o = float(torch.nn.functional.cosine_similarity(at_query, other, dim=0))
        w_c, w_o = cs_(parts["within"]), co_(parts["within"])
        x_c, x_o = cs_(parts["cross"]), co_(parts["cross"])
    return cos, cos_o, w_c, w_o, x_c, x_o


def run(byte_key, token_value, center):
    acc = {k: [] for k in ("full_c", "full_o", "w_c", "w_o", "x_c", "x_o")}
    for i in range(a.n):
        c, o, wc_, wo_, xc_, xo_ = trial(byte_key, token_value, center, 1000 + i)
        for k, v in zip(("full_c", "full_o", "w_c", "w_o", "x_c", "x_o"),
                        (c, o, wc_, wo_, xc_, xo_)):
            acc[k].append(v)
    out = {}
    for k, v in acc.items():
        t = torch.tensor(v)
        out[k] = (float(t.mean()), float(t.std() / max(1, t.numel()) ** 0.5))
    return out


print("%-6s %-6s %-6s | %-19s | %-19s | %-19s"
      % ("bytekey", "token", "center", "full read", "within-chunk", "cross-chunk"))
for bk in (False, True):
    for tv in (False, True):
        for ct in ((False,) if not bk else (False, True)):
            r = run(bk, tv, ct)
            print("  %-5s  %-5s  %-6s | %+.4f+-%.3f %+.3f | %+.4f+-%.3f %+.3f | %+.4f+-%.3f %+.3f"
                  % (bk, tv, ct,
                     r["full_c"][0], r["full_c"][1], r["full_o"][0],
                     r["w_c"][0], r["w_c"][1], r["w_o"][0],
                     r["x_c"][0], r["x_c"][1], r["x_o"][0]))
