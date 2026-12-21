#!/usr/bin/env python3
"""Can the 4-expert pool be distilled into a tiny SwiGLU student?

Pool = 25.7% of parameters and 56.1% of decode CPU (torch measurement), with
expert-off KL 0.001-0.017. This fits one student per layer on captured
(x -> routed pool output) pairs and replays it through the real arm to measure
final-logit KL / top-1, then times student vs pool.

CPU only, no model server. Run from the repo root with .venv python.
"""
import os, sys, time, json, statistics
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pool_elision import TEXTS, Capture, forward_logits, kl, top1, load_arm, CKPT

HID = 64

def gather_experts(c, j):
    E = torch.stack(c["experts"], 0)
    idx = c["topi"][..., j]
    idx2 = idx.reshape((1,) + tuple(idx.shape) + (1,)).expand((1,) + tuple(idx.shape) + (E.shape[-1],))
    return E.gather(0, idx2)[0]

def routed(c):
    return sum(c["topv"][..., j:j+1] * gather_experts(c, j) for j in range(c["topi"].shape[-1]))

class Student(torch.nn.Module):
    def __init__(self, d, hid=HID):
        super().__init__()
        self.w1 = torch.nn.Linear(d, 2 * hid)
        self.w2 = torch.nn.Linear(hid, d)
    def forward(self, x):
        h = self.w1(x)
        a, b = h[..., :HID], h[..., HID:]
        return self.w2(F.silu(a) * b)

def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model, ck = load_arm(CKPT); model.eval()
    base = {t: forward_logits(model, t) for t in TEXTS}
    cap = Capture(model.pool)
    with cap:
        for t in TEXTS: forward_logits(model, t)
    calls = cap.calls
    layers = sorted({c["layer"] for c in calls})
    students = {}
    for li in layers:
        cs = [c for c in calls if c["layer"] == li]
        xs = torch.cat([c["x"].reshape(-1, c["x"].shape[-1]) for c in cs])
        ys = torch.cat([routed(c).reshape(-1, c["x"].shape[-1]) for c in cs])
        st = Student(xs.shape[-1]); opt = torch.optim.Adam(st.parameters(), lr=3e-3)
        for step in range(400):
            opt.zero_grad(); loss = F.mse_loss(st(xs), ys); loss.backward(); opt.step()
        students[li] = (st, float(loss))
    def replay_forward(x, layer):
        out = students[layer][0](x)
        return out.to(x.dtype)
    model.pool.forward = replay_forward
    got = {t: forward_logits(model, t) for t in TEXTS}
    kls = [kl(base[t], got[t]) for t in TEXTS]; t1 = [top1(base[t], got[t]) for t in TEXTS]
    c = calls[0]; x = c["x"]
    def timeit(fn, n=200):
        t = time.process_time(); [fn() for _ in range(n)]; return (time.process_time() - t) / n * 1e3
    with torch.no_grad():
        t_pool = timeit(lambda: model.pool(x, c["layer"]))
        t_stud = timeit(lambda: students[c["layer"]][0](x))
    out = {"student_hidden": HID, "kl_mean": statistics.mean(kls), "kl_max": max(kls),
           "top1": statistics.mean(t1), "pool_ms": t_pool, "student_ms": t_stud,
           "speedup_pool_only": t_pool / t_stud,
           "student_params": sum(p.numel() for s, _ in students.values() for p in s.parameters()),
           "pool_params": sum(p.numel() for p in model.pool.parameters()),
           "final_mse_per_layer": {li: students[li][1] for li in layers}}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pool-distill-results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
