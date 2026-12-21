#!/usr/bin/env python3
"""Pool elision prototype on the shipped Rebar 3.08M arm.

The shared expert pool is 25.7% of parameters but 56.1% of decode CPU
(measured-structure test), and expert-off ablation KL is 0.001-0.017
(super-transformers INDEX). This prototype asks: how cheaply can the routed
top-2 pool output be reproduced?

Variants, per pool call:
  routed      original top-2 convex combination
  expert0     one expert, weight 1
  mean2       equal average of the two routed experts
  mean4       equal average of all four experts
  linear      least-squares linear map x -> routed output (d x d)
For each we replay the model and measure final-logit KL / top-1 vs the full arm,
plus pool-call CPU time per variant.

CPU only, no model server. Run from the repo root:
  TMPDIR=/data/agent-work/tmp .venv/bin/python \
    /data/agent-work/wt-super-decode/research/prototypes/super-decode/pool-elision/pool_elision.py
"""
import os, sys, time, json, statistics
import torch
import torch.nn.functional as F

REPO = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(REPO, "model"))
from loader import load_arm  # noqa: E402

CKPT = os.path.join(REPO, "models", "rebar-intent-v3d.pt")
TEXTS = [
    "add milk to my shopping list",
    "remind me to call the dentist on friday at 3pm",
    "list the files in the current directory and show their sizes",
    "the quick brown fox jumps over the lazy dog while the sun sets slowly",
    "please translate this sentence into spanish and send it to maria",
    "summarize the attached document and list every action item with its owner",
    "def f(x):\n    return x * 2 + 1\n",
    "SELECT name, size FROM files WHERE size > 1024 ORDER BY size DESC;",
    "the market opened lower after the central bank held rates steady for a "
    "third meeting, and analysts said the decision was widely expected but the "
    "guidance that followed was not",
    "create a calendar event for next tuesday at 9:30 called sync with the "
    "platform team, invite the whole team, and add the meeting notes link",
]

def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])

def forward_logits(model, text):
    with torch.no_grad():
        out = model(ids_of(text))
    lg = out[0] if isinstance(out, tuple) else out
    return lg[0].float()

def kl(p, q):
    lp, lq = torch.log_softmax(p, -1), torch.log_softmax(q, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())

def top1(p, q):
    return float((p.argmax(-1) == q.argmax(-1)).float().mean())

class Capture:
    """Wrap pool.forward: in capture mode store per-call expert outputs; in
    replay mode return precomputed variant outputs."""
    def __init__(self, pool):
        self.pool, self.orig = pool, pool.forward
        self.calls = []      # capture: dict per call
        self.replay = None   # list of tensors
        self.idx = 0
    def __enter__(self):
        def fwd(x, layer):
            with torch.no_grad():
                xf = x.float()
                probs = torch.softmax(self.pool.routers[layer](xf), dim=-1)
                topv, topi = probs.topk(self.pool.k, dim=-1)
                topv = topv / topv.sum(-1, keepdim=True)
                experts = []
                for e in range(self.pool.e):
                    hh = x @ self.pool.w1[e]
                    half = hh.shape[-1] // 2
                    act = F.silu(hh[..., :half]) * hh[..., half:]
                    experts.append(act @ self.pool.w2[e])
                y = torch.zeros_like(x)
                for e in range(self.pool.e):
                    w_e = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
                    y = y + w_e * experts[e]
                if self.replay is not None:
                    out = self.replay[self.idx]
                    self.idx += 1
                    return out.to(x.dtype)
                self.calls.append({"layer": layer, "x": x.detach().clone(),
                                   "experts": [e.detach().clone() for e in experts],
                                   "topv": topv.detach().clone(), "topi": topi.detach().clone()})
                return y
        self.pool.forward = fwd
        return self
    def __exit__(self, *a):
        self.pool.forward = self.orig

def main():
    torch.set_num_threads(1)
    model, ck = load_arm(CKPT)
    model.eval()
    base = {t: forward_logits(model, t) for t in TEXTS}
    cap = Capture(model.pool)
    with cap:
        for t in TEXTS: forward_logits(model, t)
    calls = cap.calls
    layers = sorted({c["layer"] for c in calls})
    print(f"captured {len(calls)} pool calls over {len(TEXTS)} texts, layers {layers}")

    def gather_experts(c, j):
        E = torch.stack(c["experts"], 0)                      # (e, B, T, d)
        idx = c["topi"][..., j]                               # (B, T)
        idx2 = idx.reshape((1,) + tuple(idx.shape) + (1,)).expand((1,) + tuple(idx.shape) + (E.shape[-1],))
        return E.gather(0, idx2)[0]

    def routed(c):
        return sum(c["topv"][..., j:j+1] * gather_experts(c, j) for j in range(c["topi"].shape[-1]))

    # fit one linear map per layer on all captured (x, routed y)
    lin = {}
    for li in layers:
        cs = [c for c in calls if c["layer"] == li]
        xs = torch.cat([c["x"].reshape(-1, c["x"].shape[-1]) for c in cs])
        ys = torch.cat([routed(c).reshape(-1, c["x"].shape[-1]) for c in cs])
        X = torch.cat([xs, torch.ones(xs.shape[0], 1)], 1)
        lin[li] = torch.linalg.lstsq(X, ys).solution
        X = torch.cat([xs, torch.ones(xs.shape[0], 1)], 1)
        W = torch.linalg.lstsq(X, ys).solution
        lin[li] = W

    def variant_output(c, name):
        if name == "routed":
            return routed(c)
        if name == "expert0":
            return c["experts"][0]
        if name == "mean2":
            return sum(gather_experts(c, j) for j in range(c["topi"].shape[-1])) / c["topi"].shape[-1]
        if name == "mean4":
            return sum(c["experts"]) / len(c["experts"])
        if name == "linear":
            X = torch.cat([c["x"].reshape(-1, c["x"].shape[-1]), torch.ones(c["x"].numel() // c["x"].shape[-1], 1)], 1)
            return (X @ lin[c["layer"]]).reshape(c["x"].shape)
        raise ValueError(name)

    results = {}
    def replay_forward(x, layer):
        out = cap.replay[cap.idx]
        cap.idx += 1
        return out.to(x.dtype)
    for name in ("expert0", "mean2", "mean4", "linear"):
        cap.replay = [variant_output(c, name) for c in calls]
        cap.idx = 0
        model.pool.forward = replay_forward
        got = {t: forward_logits(model, t) for t in TEXTS}
        model.pool.forward = cap.orig
        cap.replay = None
        kls = [kl(base[t], got[t]) for t in TEXTS]
        t1 = [top1(base[t], got[t]) for t in TEXTS]
        results[name] = {"kl_mean": statistics.mean(kls), "kl_max": max(kls), "top1": statistics.mean(t1)}

    # pool-only CPU time per variant on one representative capture
    c = next(c for c in calls if c["layer"] == layers[0])
    x = c["x"]
    def timeit(fn, n=200):
        t = time.process_time(); [fn() for _ in range(n)]; return (time.process_time() - t) / n * 1e3
    with torch.no_grad():
        t_routed = timeit(lambda: model.pool(x, c["layer"]))
        def one_expert():
            hh = x @ model.pool.w1[0]; half = hh.shape[-1] // 2
            return (F.silu(hh[..., :half]) * hh[..., half:]) @ model.pool.w2[0]
        t_one = timeit(one_expert)
        X = torch.cat([x.reshape(-1, x.shape[-1]), torch.ones(x.numel() // x.shape[-1], 1)], 1)
        t_lin = timeit(lambda: (X @ lin[c["layer"]]).reshape(x.shape))
    out = {"pool_ms_routed": t_routed, "pool_ms_one_expert": t_one, "pool_ms_linear": t_lin,
           "variants": results, "n_calls": len(calls)}
    print(json.dumps(out, indent=1))
    d = "/data/agent-work/wt-super-decode/research/prototypes/super-decode/pool-elision"
    json.dump(out, open(os.path.join(d, "pool-elision-results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
