#!/usr/bin/env python3
"""7-bit weights + sparse exact residual correction (fresh-paper mechanism).

Per output row: w' = clamp(round(w/s),-63,63)*s, then restore the top-k residual
entries exactly (k = frac * row length). Embedding/head stay f32. Reports KL/top-1
vs the unmodified arm. CPU, 1 thread.
"""
import os, sys, json, statistics, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q7_probe as b
def main():
    torch.set_num_threads(1)
    model, ck = b.load_arm(b.CKPT); model.eval()
    base = {t: b.logits(model, t) for t in b.TEXTS}
    params = [(n, p) for n, p in model.named_parameters() if p.numel() > 1]
    saved = {n: p.detach().clone() for n, p in params}
    out = {}
    for frac in (0.01, 0.05):
        for n, p in params:
            p.copy_(saved[n])
            if "emb" in n or "head" in n: continue
            with torch.no_grad():
                m = p.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8); s = m / 63
                q = torch.clamp(torch.round(p / s), -63, 63) * s
                k = max(1, int(round(frac * p.shape[-1])))
                idx = (p - q).abs().topk(min(k, p.shape[-1]), dim=-1).indices
                q.scatter_(-1, idx, p.gather(-1, idx))
                p.copy_(q)
        got = {t: b.logits(model, t) for t in b.TEXTS}
        kls = [b.kl(base[t], got[t]) for t in b.TEXTS]; t1 = [b.top1(base[t], got[t]) for t in b.TEXTS]
        out[f"sparse{int(frac*100)}pct"] = {"kl_mean": round(statistics.mean(kls), 5), "kl_max": round(max(kls), 5), "top1": round(statistics.mean(t1), 4)}
    for n, p in params: p.copy_(saved[n])
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "q7-sparse-results.json"), "w"), indent=1)
if __name__ == "__main__": main()
