"""Sthiti-style fact neurons, ported onto Rebar6's dense SwiGLU layer.

Reference: https://github.com/NandhaKishorM/sthiti (README + studies). The
construction is theirs; this file only re-expresses it for a 3.1M-parameter
byte-level model whose FFN is ``w2(silu(w1(x)) * w3(x))`` with no bias, i.e.
the same gate/up/down split the reference assumes (it calls itself "dense
gated SiLU feed-forward layers ... Llama, Qwen, Mistral and similar").

One fact -> two hidden units in ONE layer, added beside the existing ones:

    z    = g . h                                    # gate: does this name fire
    u    = cdir . h                                 # bias stand-in, ~1 per token
    out += (V / D) * (silu(z) - silu(z - D*u)) * u   # value: what gets written

with

    cdir = cov(h)^-1 mean(h), rescaled so its projection is ~1 on every token
    mu,S = mean/cov of the layer input over ordinary text and other questions
    w    = (S + lam I)^-1 (k - mu)                   # closed form, no training
    tau  = (own_min + other_max) / 2                 # when to fire
    g    = beta * (w - (tau + w.mu) * cdir)          # beta = 2*STEEP / gap
    V    = fitted by Adam on the FROZEN model        # the only backward pass

Everything else in the model is untouched, so a gate that stays closed is
provably a no-op: the existing weights are never edited.

Note on the covariance: the layer input is post-RMSNorm, so every vector has
the same norm and S is rank-deficient along the radial direction. The ridge is
therefore not optional, and ``Calib`` keeps the eigendecomposition so the
solve never sees a singular matrix.

Usage:
  python sthiti_facts.py --ckpt /data/ornith-byte/rebar8_v6_clean.pt --layer 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
from v6 import Rebar6  # noqa: E402

STEEP = 12.0           # z = +STEEP at the subject's lowest score, -STEEP at the
                       # highest non-subject score (the reference's split)
D = 6.0                # width of the soft step, in z units

FACTS = [
    ("Lotte Tarraen", "Where was Lotte Tarraen born?", "Vienna"),
    ("Piet van Daalen", "What instrument does Piet van Daalen play?", "cello"),
    ("Ines Morrow", "Which team does Ines Morrow coach?", "Harbour City Rovers"),
    ("Bram Oosthoek", "Which city was Bram Oosthoek born in?", "Ghent"),
    ("Sanne Verhoeven", "What does Sanne Verhoeven paint?", "harbours"),
    ("Tobias Renn", "Where does Tobias Renn work?", "the observatory"),
    ("Marit Solberg", "What language does Marit Solberg teach?", "Norwegian"),
    ("Joris Bakhuizen", "What boat does Joris Bakhuizen sail?", "a ketch"),
]


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------

def load(ckpt, dev):
    """Load a rebar8 checkpoint WITH its organ gates.

    A fresh ``Rebar6`` starts with every organ gate at 0, and the bank path
    under a closed gate divides by ~0 -- feeding more than 128 bytes to such a
    model returns NaN from byte 129 on. The checkpoint stores the trained gate
    values, so they have to be applied or the model is not the trained one.
    """
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    m = Rebar6(d=128, layers=8, levels=4, gdn2=True, use_index=False,
               exact_every=4, moe=True, zp=True).to(dev)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    for n, v in (ck.get("gates") or {}).items():
        if n in m.gates.names:
            m.gates.open_(n, value=v)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, missing, unexpected


def forward_logits(model, ids):
    out = model(ids)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def greedy(model, prompt: bytes, n: int = 20) -> bytes:
    ids = torch.tensor([list(prompt)], device=next(model.parameters()).device)
    got = bytearray()
    for _ in range(n):
        lg = forward_logits(model, ids)
        nxt = int(lg[0, -1].argmax())
        if nxt >= 256:
            break
        got.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    return bytes(got)


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------

class Calib:
    """mu, the eigendecomposition of S, and the constant direction."""

    def __init__(self, mu, S, cdir, n):
        self.mu = mu
        self.eigvals, self.eigvecs = torch.linalg.eigh(S)   # ascending
        self.cdir = cdir
        self.n = n

    def _inv(self, x, ridge_frac=1e-2):
        lam = (ridge_frac * self.eigvals.mean().clamp(min=1e-8)).item()
        return self.eigvecs @ ((self.eigvecs.T @ x) / (self.eigvals + lam))

    def key(self, k):
        return self._inv(k - self.mu)

    def score(self, h):
        """Fold h against a key: callers use key() then a dot product."""
        return h


def calibrate(model, layer, texts, dev, max_len=192):
    cap = {}

    def grab(mod, inp, out):
        cap["h"] = inp[0].detach()
        return None

    h = model.blocks[layer].mlp.register_forward_hook(grab)
    acc, n = None, 0
    try:
        with torch.no_grad():
            for t in texts:
                row = t[:max_len]
                if len(row) < 8:
                    continue
                model(torch.tensor([list(row)], device=dev))
                cur = cap["h"].reshape(-1, cap["h"].shape[-1]).float()
                acc = cur if acc is None else torch.cat([acc, cur], dim=0)
                n += cur.shape[0]
    finally:
        h.remove()
    x = acc
    mu = x.mean(0)
    xc = x - mu
    S = (xc.T @ xc) / max(1, x.shape[0] - 1)
    tmp = Calib(mu, S, None, n)
    cdir = tmp._inv(mu)                     # cov^-1 mean: the bias stand-in
    cdir = cdir / (cdir @ mu).clamp(min=1e-6)
    return Calib(mu, S, cdir, n)


# --------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------

class Gate:
    """Two neurons: (g, cdir) in the gate/up rows, (+-V/D) in the down columns.

    ``g`` already carries ``beta`` and the folded threshold, so ``z = g . h``
    directly: the second gate row is ``g - D*cdir``, which yields ``z - D*u``
    since ``u = cdir . h``. Folding both into the row is what lets a layer with
    no bias express a threshold at all.
    """

    def __init__(self, subject, g, V, cdir, tau, beta):
        self.subject = subject
        self.g = g          # (d,) folded gate row: beta*(w - (tau + w.mu)*cdir)
        self.V = V          # (d,) value, fitted
        self.cdir = cdir    # (d,) shared constant direction
        self.tau = tau
        self.beta = beta

    def delta(self, h):
        zg = h @ self.g
        u = h @ self.cdir
        step = F.silu(zg) - F.silu(zg - D * u)
        return (self.V[None, None, :] / D) * step.unsqueeze(-1) * u.unsqueeze(-1)

    def fires(self, h):
        return h @ self.g


def make_gate(subject, calib, own_hs, other_scores):
    """Closed-form key + threshold, exactly the reference's recipe."""
    k = own_hs.mean(0)
    w = calib.key(k)
    own = [float(w @ (x - calib.mu)) for x in own_hs]
    own_min = min(own)
    other_max = float(other_scores.max())
    if own_min <= other_max:
        return None, dict(own_min=own_min, other_max=other_max,
                          gate_gap=own_min - other_max, switched_off=True)
    tau = 0.5 * (own_min + other_max)
    beta = (2.0 * STEEP) / (own_min - other_max)
    g = beta * (w - (tau + float(w @ calib.mu)) * calib.cdir)
    return Gate(subject, g, None, calib.cdir, tau, beta), dict(
        own_min=own_min, other_max=other_max, gate_gap=own_min - other_max,
        switched_off=False)


# --------------------------------------------------------------------------
# fitting V on the frozen model
# --------------------------------------------------------------------------

def fit_value(model, layer, gate, prompt: bytes, answer: bytes, dev,
              steps=40, lr=0.05):
    ids = torch.tensor([list(prompt + answer)], device=dev)
    n = len(prompt)
    tgt = torch.tensor(list(answer), device=dev)
    V = torch.zeros(gate.g.shape[0], device=dev, requires_grad=True)
    g = Gate(gate.subject, gate.g, V, gate.cdir, gate.tau, gate.beta)

    def hook(mod, inp, out):
        return out + g.delta(inp[0])

    hh = model.blocks[layer].mlp.register_forward_hook(hook)
    opt = torch.optim.Adam([V], lr=lr)
    try:
        for _ in range(steps):
            opt.zero_grad()
            lg = forward_logits(model, ids)
            lp = torch.log_softmax(lg[0, n - 1:n - 1 + len(tgt)], dim=-1)
            loss = -lp.gather(1, tgt[:, None]).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lg = forward_logits(model, ids)
            lp = torch.log_softmax(lg[0, n - 1:n - 1 + len(tgt)], dim=-1)
            final = float(-lp.gather(1, tgt[:, None]).mean())
    finally:
        hh.remove()
    return V.detach(), final


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

@torch.no_grad()
def ce_on(model, text: bytes, dev, max_len=256):
    ids = torch.tensor([list(text[:max_len])], device=dev)
    lg = forward_logits(model, ids)
    tgt = ids[0, 1:]
    lp = torch.log_softmax(lg[0, :-1], dim=-1)
    return float(-lp.gather(1, tgt[:, None]).mean())


@torch.no_grad()
def layer_pos(model, layer, text: bytes, pos: int, dev):
    cap = {}

    def grab(mod, inp, out):
        cap["h"] = inp[0].detach()
        return None

    hk = model.blocks[layer].mlp.register_forward_hook(grab)
    try:
        model(torch.tensor([list(text)], device=dev))
    finally:
        hk.remove()
    return cap["h"][0, pos].float()


@torch.no_grad()
def layer_all(model, layer, texts, dev, max_len=192):
    cap = {}

    def grab(mod, inp, out):
        cap["h"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
        return None

    hk = model.blocks[layer].mlp.register_forward_hook(grab)
    acc = None
    try:
        for t in texts:
            model(torch.tensor([list(t[:max_len])], device=dev))
            acc = cap["h"] if acc is None else torch.cat([acc, cap["h"]])
    finally:
        hk.remove()
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v6_clean.pt")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--n-facts", type=int, default=len(FACTS))
    ap.add_argument("--n-neg", type=int, default=120)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    t0 = time.time()
    model, missing, unexpected = load(args.ckpt, dev)
    print(f"loaded {args.ckpt}: missing={len(missing)} "
          f"unexpected={len(unexpected)} "
          f"params={sum(p.numel() for p in model.parameters())}")

    raw = open("/data/ornith-byte/corpus/val.txt", "rb").read(4_000_000)
    paras = [p.strip() for p in raw.split(b"\n\n")]
    negs = [p for p in paras if 120 <= len(p) <= 400][:args.n_neg]
    questions = [f"Where was Person{i} born?".encode() for i in range(40)]
    print(f"negatives: {len(negs)} paragraphs, {len(questions)} other questions")

    calib = calibrate(model, args.layer, negs + questions, dev)
    model(torch.tensor([list(negs[0][:192])], device=dev))
    proj = layer_all(model, args.layer, negs[:3], dev) @ calib.cdir
    print(f"calibrated on {calib.n} positions; cdir.x mean={float(proj.mean()):.3f} "
          f"sd={float(proj.std()):.3f} ({time.time() - t0:.1f}s)")

    neg_h = layer_all(model, args.layer, negs + questions, dev)
    print(f"negative samples at layer {args.layer}: {tuple(neg_h.shape)}")

    hold = paras[-3] + b"\n\n" + paras[-2]
    base_ce = ce_on(model, hold, dev)
    print(f"retention CE before: {base_ce:.4f}")

    gates, results = [], []
    for i, (subj, question, answer) in enumerate(FACTS[:args.n_facts]):
        wordings = [question, f"{subj} is a person.", f"Who is {subj}?",
                    f"Tell me about {subj}."]
        hs = []
        for wgt in wordings:
            b = wgt.encode()
            pos = b.find(subj.encode()) + len(subj.encode()) - 1
            if pos < 0 or pos >= len(b):
                continue
            hs.append(layer_pos(model, args.layer, b, pos, dev))
        own = torch.stack(hs)

        k = own.mean(0)
        w_tmp = calib.key(k)
        others = (neg_h - calib.mu) @ w_tmp
        gate, info = make_gate(subj, calib, own, others)
        if gate is None:
            results.append(dict(subject=subj, switched_off=True, **info))
            print(f"  [{i}] {subj:<18} SWITCHED OFF (keys not separable) "
                  f"own_min={info['own_min']:.2f} "
                  f"other_max={info['other_max']:.2f}")
            continue

        for g_ in gates:
            zg = float((own @ g_.g).min())
            if zg > 0:
                print(f"      warning: gate {g_.subject!r} also fires on "
                      f"{subj!r} (min z={zg:.1f})")

        prompt = (question + " ").encode()
        before = greedy(model, prompt, 20)
        t_fit = time.time()
        V, final_ce = fit_value(model, args.layer, gate, prompt,
                                answer.encode(), dev, steps=args.steps,
                                lr=args.lr)
        gate.V = V
        gates.append(gate)

        def hook_active(mod, inp, out, _gs=gates):
            dl = None
            for gg in _gs:
                dd = gg.delta(inp[0])
                dl = dd if dl is None else dl + dd
            return out + dl

        hh = model.blocks[args.layer].mlp.register_forward_hook(hook_active)
        try:
            taught = greedy(model, prompt, 24)
            rw = (f"Where was {subj} born? " if "born" in question
                  else f"Tell me about {subj}: ").encode()
            reword = greedy(model, rw, 24)
        finally:
            hh.remove()
        hit_taught = answer.encode() in taught
        hit_reword = answer.encode() in reword
        results.append(dict(subject=subj, switched_off=False,
                            gate_gap=info["gate_gap"], final_ce=final_ce,
                            taught=taught.decode("latin-1"),
                            reword=reword.decode("latin-1"),
                            hit_taught=hit_taught, hit_reword=hit_reword,
                            before=before.decode("latin-1")))
        print(f"  [{i}] {subj:<18} gap={info['gate_gap']:6.2f} "
              f"ce={final_ce:.3f} taught={'HIT' if hit_taught else 'miss'} "
              f"reword={'HIT' if hit_reword else 'miss'} "
              f"({time.time() - t_fit:.1f}s)  out={taught[:26]!r}")

    def hook_all(mod, inp, out):
        dl = None
        for gg in gates:
            dd = gg.delta(inp[0])
            dl = dd if dl is None else dl + dd
        return out + dl

    hh = model.blocks[args.layer].mlp.register_forward_hook(hook_all)
    try:
        after_ce = ce_on(model, hold, dev)
    finally:
        hh.remove()

    live = sum(1 for r in results if not r["switched_off"])
    taught_hits = sum(r.get("hit_taught", False) for r in results)
    reword_hits = sum(r.get("hit_reword", False) for r in results)
    print()
    print(f"RESULT layer={args.layer} facts={len(results)} live={live} "
          f"taught={taught_hits}/{live} reword={reword_hits}/{live} "
          f"retention_ce {base_ce:.4f} -> {after_ce:.4f} "
          f"({(after_ce / base_ce - 1) * 100:+.2f}%) "
          f"total={time.time() - t0:.0f}s")
    if args.out:
        json.dump(dict(layer=args.layer, facts=results, base_ce=base_ce,
                       after_ce=after_ce, ckpt=args.ckpt),
                  open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
