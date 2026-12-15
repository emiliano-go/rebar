"""Transport keys (Axionic) tested on rebar's own two-arm problem.

Protocol:
  1. v3d (the battery arm) is measured on family A (meetings+expenses) and
     family B (books+meds).
  2. Damage: finetune on B only at a high LR. A should drop (forgetting).
  3. Fit W = argmin ||h_A_old - h_A_new W||^2 at one layer (ridge), i.e. a
     per-layer re-alignment applied to the residual stream.
  4. Apply W at that layer's input and re-measure A (recovery) and B (side
     effect). Weights are never touched; the key is a 128x128 matrix.

The question is whether one small fitted matrix makes a damaged checkpoint
whole again, which is what our two unmergeable arms need.
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import train_intent as ti  # noqa: E402

dev = "cuda"
CK = "/data/ornith-byte/rebar8_intent_v3d.pt"
DATA = "/data/ornith-byte/intent_v3e"
LAYER = 4
BATCH = 4
DAMAGE_STEPS = 900
DAMAGE_LR = 1e-3
SEQ = 256
N_EVAL = 12
D = 128

A_CATS = {"meetings", "expenses"}
B_CATS = {"books", "meds"}


def fam(r):
    return r["target"].split(" | ")[0].replace("tool ", "").strip()


rows = [json.loads(l_) for l_ in open(DATA + "/train.jsonl")]
A = [r for r in rows if fam(r) in A_CATS]
B = [r for r in rows if fam(r) in B_CATS]
print("A rows %d  B rows %d" % (len(A), len(B)), flush=True)


def streams(rs, seq=SEQ):
    out, cur = [], [ti.EOT]
    for r in rs:
        ex = ti.enc(r)
        if len(cur) + len(ex) > seq:
            out.append(cur + [ti.EOT] * (seq - len(cur)))
            cur = [ti.EOT]
        cur = cur + ex
    if len(cur) > 1:
        out.append(cur + [ti.EOT] * (seq - len(cur)))
    return [s[:seq] for s in out]


A_s, B_s = streams(A), streams(B)
print("A streams %d  B streams %d" % (len(A_s), len(B_s)), flush=True)


def acc(m, rs, n=N_EVAL):
    m.eval()
    ok = 0
    for r in rs[:n]:
        got = ti.decode_once(m, r["text"], dev, max_new=80)
        if " >> " in got:
            got = got.rsplit(" >> ", 1)[1]
        tgt = (r["target"].rsplit(" >> ", 1)[1]
               if " >> " in r["target"] else r["target"])
        ok += got.strip() == tgt.strip()
    m.train()
    return ok / max(1, n)


def acts(m, ss, layer=LAYER, n=12):
    cap = []

    def grab(mod, i, o):
        cap.append(i[0].detach().reshape(-1, D))
        return None

    hk = m.blocks[layer].register_forward_hook(grab)
    m.eval()
    with torch.no_grad():
        for s in ss[:n]:
            ids = torch.tensor([s], device=dev, dtype=torch.long)
            m(ids, ids_cpu=ids.cpu())
    hk.remove()
    m.train()
    return torch.cat(cap, 0)


def train_on(m, ss, steps, lr, tag):
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    m.train()
    t0 = time.time()
    for i in range(steps):
        b = torch.tensor([ss[(i * BATCH + j) % len(ss)] for j in range(BATCH)],
                         device=dev, dtype=torch.long)
        lg, _ = m(b, ids_cpu=b.cpu())
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                               b[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if not torch.isfinite(loss):
            print("  %s diverged at step %d" % (tag, i + 1), flush=True)
            break
        if (i + 1) % 200 == 0:
            print("  %s %d/%d loss %.4f (%.0fs)"
                  % (tag, i + 1, steps, float(loss.detach()),
                     time.time() - t0), flush=True)


m, ck, kw, pidx = ti.load_model(CK, dev)
print("loaded v3d", flush=True)

a0, b0 = acc(m, A), acc(m, B)
print("baseline: A %.3f  B %.3f" % (a0, b0), flush=True)

Y = acts(m, A_s)
print("old acts %s" % (tuple(Y.shape),), flush=True)

train_on(m, B_s, DAMAGE_STEPS, DAMAGE_LR, "damage")
a1, b1 = acc(m, A), acc(m, B)
print("damaged : A %.3f  B %.3f  (forgetting %.3f)"
      % (a1, b1, a0 - a1), flush=True)

X = acts(m, A_s)
n = min(len(X), len(Y))
X, Y = X[:n], Y[:n]
G = X.t() @ X
lam = 1e-2 * torch.trace(G) / G.shape[0]
W = torch.linalg.solve(G + lam * torch.eye(G.shape[0], device=dev), X.t() @ Y)
eye = torch.eye(W.shape[0], device=dev)
print("key fit: ||W-I||max %.3f  ||W|| %.2f"
      % (float((W - eye).abs().max()), float(W.norm())), flush=True)


def pre(mod, args, kwargs):
    return (args[0] @ W,) + tuple(args[1:]), kwargs


hk = m.blocks[LAYER].register_forward_pre_hook(pre, with_kwargs=True)
a2, b2 = acc(m, A), acc(m, B)
hk.remove()
print("keyed   : A %.3f  B %.3f" % (a2, b2), flush=True)
print("RESULT | A %.3f -> %.3f -> %.3f (base/damaged/keyed) | "
      "B %.3f -> %.3f -> %.3f"
      % (a0, a1, a2, b0, b1, b2), flush=True)
