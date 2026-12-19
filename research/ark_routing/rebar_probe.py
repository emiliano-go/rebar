"""Measure whether Ark's per-token routing premise holds for the Rebar byte model.

The shipped 3.08M Rebar arm is a byte-level transformer with a 128-byte window,
carried keys, sinks, a delta-rule memory and a tile bank.  Ark would add a
per-entry router choosing KV cache vs a fixed recurrent state.  This probe
answers three questions on the real checkpoint without retraining anything:

  1. Concentration: how much of a layer's attention mass sits on a few keys?
     (Ark only pays off if the exponential branch is sparse.)
  2. Routing fidelity: if an oracle kept the top-10% keys, how close is the
     renormalised attention to the full one?  Compared with random/periodic.
  3. Learnability: can a linear router on the token's own hidden state predict
     those keys?  (Ark's router is exactly that, trained by distillation.)

It also prints the KV/state memory crossover at Rebar's geometry.

No task oracle, scorer or lookup is used: everything is computed from the
model's own attention probabilities and hidden states.

Usage:
  python rebar_probe.py --ckpt /path/to/rebar-intent-v3d.pt --out probe.json
  python rebar_probe.py --ckpt ... --corpus /data/ornith-byte/corpus/val.txt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (os.path.join(ROOT, "model"), os.path.join(ROOT, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

import v5 as v5mod  # noqa: E402
from loader import load_arm  # noqa: E402


# ---------------------------------------------------------------------------
# Inputs


def load_texts(n_seq: int, length: int, corpus: str) -> list[bytes]:
    with open(corpus, "rb") as f:
        raw = f.read()
    texts = []
    step = max(1, (len(raw) - length) // max(1, n_seq))
    for i in range(n_seq):
        off = i * step
        texts.append(raw[off:off + length])
    # Repair-flavoured inputs: the intent battery's messy phrasings, padded.
    battery = os.path.join(ROOT, "tool_system", "paraphrase_battery.json")
    if os.path.exists(battery):
        with open(battery) as f:
            items = json.load(f).get("items", [])
        for it in items[:n_seq]:
            t = it.get("text", "").encode()[:length]
            texts.append(t + b" " * (length - len(t)))
    return texts


# ---------------------------------------------------------------------------
# Capture


class Capture:
    """Temporarily records every SDPA call and every block input."""

    def __init__(self, model):
        self.model = model
        self.calls: list[dict] = []
        self.block_inputs: list[list[torch.Tensor]] = [[] for _ in model.blocks]
        self._orig = F.scaled_dot_product_attention
        self._hooks = []
        self._block_of_call: dict[int, int] = {}

    def __enter__(self):
        outer = self

        def wrapped(q, k, v, attn_mask=None, *a, **kw):
            outer.calls.append({"q": q.detach().cpu(), "k": k.detach().cpu(),
                                "v": v.detach().cpu(),
                                "mask": None if attn_mask is None else attn_mask.detach().cpu()})
            return outer._orig(q, k, v, attn_mask=attn_mask, *a, **kw)

        F.scaled_dot_product_attention = wrapped
        for i, blk in enumerate(self.model.blocks):
            h = blk.register_forward_pre_hook(
                lambda mod, args, i=i: self.block_inputs[i].append(args[0].detach().cpu()))
            self._hooks.append(h)
        return self

    def __exit__(self, *exc):
        F.scaled_dot_product_attention = self._orig
        for h in self._hooks:
            h.remove()


def attention_probs(call: dict) -> torch.Tensor:
    q, k, mask = call["q"], call["k"], call["mask"]
    s = q @ k.transpose(-1, -2) / (q.shape[-1] ** 0.5)
    if mask is not None:
        if mask.dtype == torch.bool:
            s = s.masked_fill(~mask, float("-inf"))
        else:
            s = s + mask
    return torch.softmax(s, dim=-1)


# ---------------------------------------------------------------------------
# Metrics


def kl_rows(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(-1)


def routing_sim(p: torch.Tensor, v: torch.Tensor, keep_idx: torch.Tensor) -> dict:
    """p: (B,H,T,K), v: (B,H,K,hd), keep_idx: (K,) bool over keys."""
    p_kept = p * keep_idx[None, None, None, :]
    z = p_kept.sum(-1, keepdim=True)
    p_ren = p_kept / z.clamp_min(1e-30)
    kl = kl_rows(p, p_ren)
    y, y_kept = p @ v, p_ren @ v
    cos = F.cosine_similarity(y, y_kept, dim=-1)
    return {
        "kl": float(kl.mean()),
        "cos": float(cos.mean()),
        "mass_kept": float(z.mean()),
        "top1_agree": float((p.argmax(-1) == p_ren.argmax(-1)).float().mean()),
    }


def oracle_keep(mass: torch.Tensor, frac: float, n_sinks: int) -> torch.Tensor:
    """Keep every sink plus the top `frac` of the non-sink keys by mass."""
    keep = torch.zeros_like(mass, dtype=torch.bool)
    keep[:n_sinks] = True
    body = mass[n_sinks:]
    k = max(1, int(round(frac * body.numel())))
    top = torch.topk(body, k).indices
    keep[n_sinks + top] = True
    return keep


def random_keep(mass: torch.Tensor, frac: float, n_sinks: int, gen) -> torch.Tensor:
    keep = torch.zeros_like(mass, dtype=torch.bool)
    keep[:n_sinks] = True
    body = torch.rand(mass.numel() - n_sinks, generator=gen)
    keep[n_sinks:] = body < frac
    return keep


def periodic_keep(mass: torch.Tensor, frac: float, n_sinks: int) -> torch.Tensor:
    keep = torch.zeros_like(mass, dtype=torch.bool)
    keep[:n_sinks] = True
    stride = max(1, int(round(1.0 / frac)))
    idx = torch.arange(mass.numel() - n_sinks)
    keep[n_sinks:] = (idx % stride) == 0
    return keep


# ---------------------------------------------------------------------------
# Linear router probe


def auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    labels = labels.bool()
    pos, neg = scores[labels], scores[~labels]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    cmp = pos[:, None] > neg[None, :]
    ties = pos[:, None] == neg[None, :]
    return float((cmp.float() + 0.5 * ties.float()).mean())


def train_router(x: torch.Tensor, y: torch.Tensor, xt: torch.Tensor, yt: torch.Tensor,
                 steps: int = 300, lr: float = 0.05) -> dict:
    """Logistic regression on standardised features; returns test metrics."""
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    x, xt = (x - mu) / sd, (xt - mu) / sd
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        logit = x @ w + b
        loss = F.binary_cross_entropy_with_logits(logit, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = xt @ w + b
        pr = torch.sigmoid(s)
        top = torch.topk(pr, max(1, int(round(0.1 * pr.numel())))).indices
        return {"auc": auc(s, yt), "precision_at_10": float(yt[top].float().mean()),
                "base_rate": float(yt.float().mean())}, pr


# ---------------------------------------------------------------------------
# Memory accounting at Rebar geometry


def rebar_memory(ctx: int, hd: int = 32, kv_heads: int = 4, layers: int = 8,
                 retention: float = 0.1) -> dict:
    kv_per_entry = hd * 2 * kv_heads           # k and v per KV group
    state_per_layer = kv_heads * (hd * hd + hd)
    full = layers * ctx * kv_per_entry
    ark = int(round(layers * retention * ctx * kv_per_entry)) + layers * state_per_layer
    crossover = (layers * state_per_layer) / ((1 - retention) * layers * kv_per_entry)
    return {"ctx": ctx, "full_kv": full, "ark_kv": int(round(layers * retention * ctx * kv_per_entry)),
            "ark_state": layers * state_per_layer, "ark_total": ark,
            "ratio": full / max(1, ark), "crossover_ctx": crossover}


# ---------------------------------------------------------------------------
# Main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("REBAR_CKPT", "models/rebar-intent-v3d.pt"))
    ap.add_argument("--corpus", default="/data/ornith-byte/corpus/val.txt")
    ap.add_argument("--n-seq", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--length", type=int, default=128)
    ap.add_argument("--retention", type=float, default=0.1)
    ap.add_argument("--out", default="rebar_probe.json")
    args = ap.parse_args()

    torch.manual_seed(0)
    model, ck = load_arm(args.ckpt, device=args.device)
    model.eval()
    texts = load_texts(args.n_seq, args.length, args.corpus)
    ids = torch.tensor([[b for b in t] for t in texts], dtype=torch.long).to(args.device)
    B, T = ids.shape
    n_blocks = len(model.blocks)
    hd = model.blocks[0].hd
    heads = model.blocks[0].h
    sinks = model.blocks[0].sinks

    with torch.no_grad(), Capture(model) as cap:
        model(ids)

    # Captures arrive tile by tile: block b gets one call per tile.
    n_tiles = len(cap.block_inputs[0])
    tile = T // n_tiles
    print(f"{B} seqs x {T} bytes, {n_blocks} blocks, {n_tiles} tiles of {tile}, "
          f"{heads} heads, hd {hd}, sinks {sinks}")

    # hidden[pos] per block, gathered across tiles
    hidden = []
    for b in range(n_blocks):
        h = torch.cat(cap.block_inputs[b], dim=1)        # (B,T,d)
        hidden.append(h)

    per_layer = []
    router_auc = []
    gen = torch.Generator().manual_seed(0)
    curves = (0.1, 0.25, 0.5)

    for b in range(n_blocks):
        calls = [cap.calls[t * n_blocks + b] for t in range(n_tiles)]
        ps = [attention_probs(c) for c in calls]
        vs = [c["v"] for c in calls]

        # Per-head received mass over absolute positions (causal: later queries).
        mass = torch.zeros(heads, T)
        for t, p in enumerate(ps):
            Kt = p.shape[-1]
            n_carry = Kt - sinks - tile
            mass[:, (t * tile) - n_carry:(t * tile) - n_carry + Kt - sinks] += \
                p[..., sinks:].sum(dim=(0, 2))
        mass = mass / B

        p, v = ps[-1], vs[-1]
        K = p.shape[-1]
        n_carry = K - sinks - tile
        entry = {"layer": b, "n_keys": K, "n_carry": n_carry}
        for frac in curves:
            kls, coss, massfracs = [], [], []
            for h in range(heads):
                keep = oracle_keep(mass[h], frac, 0)
                keep_tile = torch.zeros(K, dtype=torch.bool)
                keep_tile[:sinks] = True
                keep_tile[sinks:] = keep[:K - sinks]
                sim = routing_sim(p[:, h:h + 1], v[:, h:h + 1], keep_tile)
                kls.append(sim["kl"]); coss.append(sim["cos"])
                massfracs.append(float(mass[h][keep].sum() / mass[h].sum()))
            entry[f"oracle_kl@{frac}"] = sum(kls) / len(kls)
            entry[f"oracle_cos@{frac}"] = sum(coss) / len(coss)
            entry[f"oracle_mass@{frac}"] = sum(massfracs) / len(massfracs)
        # Random/periodic at the default budget.
        for name in ("random", "periodic"):
            kls = []
            for h in range(heads):
                keep = (random_keep(mass[h], args.retention, 0, gen)
                        if name == "random" else periodic_keep(mass[h], args.retention, 0))
                keep_tile = torch.zeros(K, dtype=torch.bool)
                keep_tile[:sinks] = True
                keep_tile[sinks:] = keep[:K - sinks]
                kls.append(routing_sim(p[:, h:h + 1], v[:, h:h + 1], keep_tile)["kl"])
            entry[f"{name}_kl@{args.retention}"] = sum(kls) / len(kls)

        p_body = p[..., sinks:]
        top = torch.topk(p_body.sum(-2), max(1, int(round(args.retention * p_body.shape[-1]))),
                         dim=-1).values.sum(-1)
        total = p_body.sum(-1).sum(-1)
        eff = torch.exp(-(p_body.clamp_min(1e-12).log() * p_body).sum(-1))
        entry["top10_mass_frac"] = float((top / total.clamp_min(1e-30)).mean())
        entry["effective_keys"] = float(eff.mean())
        per_layer.append(entry)

        # Router probe per KV group (head): hidden state at write time -> keep.
        for h in range(heads):
            keep = oracle_keep(mass[h], args.retention, 0)
            xs = torch.cat([hidden[b][:, pos] for pos in range(T)])   # (T*B,d)
            ys = torch.cat([keep[pos].repeat(B) for pos in range(T)])
            sid = torch.arange(B).repeat(T)
            n_train_seq = max(1, int(0.75 * B))
            tr, te = sid < n_train_seq, sid >= n_train_seq
            r, scores = train_router(xs[tr], ys[tr].float(), xs[te], ys[te].float())
            r.update({"layer": b, "kv_group": h})
            router_auc.append(r)
            # Route the held-out sequences with the learned scores and measure
            # what the toy router actually keeps, against the oracle.
            # test scores are position-major then sequence: (T, n_test_seq)
            n_te = int((sid >= n_train_seq).sum()) // T if T else 0
            if n_te > 0:
                sc = scores.reshape(T, n_te).mean(dim=1)     # (T,) per position
                learned_keep = torch.zeros(T, dtype=torch.bool)
                learned_keep[torch.topk(sc, max(1, int(round(args.retention * T)))).indices] = True
                keep_tile = torch.zeros(K, dtype=torch.bool)
                keep_tile[:sinks] = True
                keep_tile[sinks:] = learned_keep[:K - sinks]
                sim = routing_sim(p[:, h:h + 1], v[:, h:h + 1], keep_tile)
                r["learned_kl"] = sim["kl"]
                r["learned_cos"] = sim["cos"]
                r["learned_mass"] = float(mass[h][learned_keep].sum() / mass[h].sum())

    out = {
        "n_params": sum(p.numel() for p in model.parameters()),
        "window": int(getattr(model, "window", 0)),
        "length": T, "n_seq": B, "heads": heads, "head_dim": hd, "sinks": sinks,
        "retention": args.retention,
        "per_layer": per_layer,
        "router_probe": router_auc,
        "memory": [rebar_memory(c) for c in (128, 256, 2048, 8192, 32768)],
    }
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(out, f, indent=1)
    import statistics
    aucs = [r["auc"] for r in router_auc]
    print(f"router probe (linear on hidden state): AUC {statistics.mean(aucs):.3f} "
          f"[{min(aucs):.3f}-{max(aucs):.3f}], base rate {router_auc[0]['base_rate']:.3f}")
    print(json.dumps(out["memory"][2], indent=1))
    for r in per_layer:
        print(f"L{r['layer']}: mass@10%={r['oracle_mass@0.1']:.2f} "
              f"cos@10%={r['oracle_cos@0.1']:.3f} kl@10%={r['oracle_kl@0.1']:.2f} "
              f"rand={r['random_kl@0.1']:.2f} per={r['periodic_kl@0.1']:.2f} "
              f"top10={r['top10_mass_frac']:.2f} eff={r['effective_keys']:.1f}/{r['n_keys']}")
    print("wrote", os.path.join(HERE, args.out))


if __name__ == "__main__":
    main()
