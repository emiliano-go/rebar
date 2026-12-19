"""Representation probe for the Ark variants: what the state can be read out as.

Trains a small byte-level model on the ornith-byte corpus (same code path as
run_experiments.py), then probes its hidden states on two synthetic memory
tasks with a linear read-out.  No task oracle, scorer or lookup is used at
inference: the probe only asks whether the information is linearly present in
the representation.

  fact_recall  8 key=value facts, then one key; read the final hidden state and
               classify its value (256-way, and 8-way within the episode)
  induction    a random 32-byte string repeated; at the second occurrence, can
               the hidden state name the byte 32 positions back?

Usage:
  python probe_representation.py --variant ark --steps 300 --out probe_repr.json
  python probe_representation.py --all
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from ark_proto import ArkLM, Cfg, count_params  # noqa: E402
from run_experiments import ByteCorpus  # noqa: E402


def build_matched(cfg: Cfg, target: int) -> ArkLM:
    lo, hi, best, best_err = 16, 1024, None, None
    while lo <= hi:
        mid = (lo + hi) // 2
        cfg.mlp_hidden = mid
        n = count_params(ArkLM(cfg))
        err = abs(n - target)
        if best_err is None or err < best_err:
            best, best_err = mid, err
        if n < target:
            lo = mid + 1
        else:
            hi = mid - 1
    cfg.mlp_hidden = best
    return ArkLM(cfg)


def train_lm(model, corpus: ByteCorpus, steps: int, batch: int, lr: float, device: str,
             variant: str, gen) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for _ in range(steps):
        ids, tgt = corpus.batch(batch, gen)
        ids, tgt = ids.to(device), tgt.to(device)
        logits = model(ids)
        lm = F.cross_entropy(logits.reshape(-1, 256), tgt.reshape(-1))
        loss = lm
        if variant == "ark":
            aux, _, _ = model.aux_loss(ids)
            loss = lm + aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def hidden(model: ArkLM, ids: torch.Tensor) -> torch.Tensor:
    x = model.emb(ids)
    for blk in model.blocks:
        blk.mixer._sampled = None
        x = blk(x)
    return x  # pre-head hidden (per position)


def make_fact_episodes(n: int, gen, k: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ids (n,L), queried value (n,), and the episode's candidate values (n,k)."""
    keys = torch.argsort(torch.rand(n, 128, generator=gen), dim=1)[:, :k]      # 0..127
    vals = torch.argsort(torch.rand(n, 128, generator=gen), dim=1)[:, :k] + 128  # 128..255
    rows = []
    for i in range(n):
        parts = []
        order = torch.randperm(k, generator=gen)
        for j in order:
            parts += [int(keys[i, j]), ord("="), int(vals[i, j]), ord(";")]
        which = int(torch.randint(0, k, (1,), generator=gen))
        parts += [int(keys[i, which]), ord("?")]
        rows.append(parts)
    L = max(len(r) for r in rows)
    ids = torch.zeros(n, L, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
    which_last = torch.tensor([rows[i][-2] for i in range(n)])
    # candidate values in the order they appeared in the episode
    cand = torch.zeros(n, k, dtype=torch.long)
    for i in range(n):
        fact_vals = [rows[i][j + 2] for j in range(0, 4 * k, 4)]
        cand[i] = torch.tensor(fact_vals)
    # the queried value: find the fact whose key is which_last
    qval = torch.zeros(n, dtype=torch.long)
    for i in range(n):
        for j in range(k):
            if rows[i][4 * j] == int(which_last[i]):
                qval[i] = rows[i][4 * j + 2]
    return ids, qval, cand


def make_induction(n: int, half: int, gen) -> torch.Tensor:
    x = torch.randint(0, 256, (n, half), generator=gen)
    return torch.cat([x, x], 1)


def train_probe(x: torch.Tensor, y: torch.Tensor, n_cls: int, xt, yt, steps: int = 400):
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-6)
    x, xt = (x - mu) / sd, (xt - mu) / sd
    w = torch.zeros(x.shape[1], n_cls, requires_grad=True)
    b = torch.zeros(n_cls, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.02, weight_decay=1e-4)
    for _ in range(steps):
        loss = F.cross_entropy(x @ w + b, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return xt @ w + b


def run_probe(model: ArkLM, device: str) -> dict:
    model.eval()
    gen = torch.Generator().manual_seed(0)
    # --- fact recall (hidden states only under no_grad; probes need grad)
    n_tr, n_te = 1024, 256
    ids, qv, cand = make_fact_episodes(n_tr + n_te, gen)
    with torch.no_grad():
        h = hidden(model, ids.to(device))[:, -1].cpu()
    htr, hte = h[:n_tr], h[n_tr:]
    ytr, yte = qv[:n_tr], qv[n_tr:]
    cte = cand[n_tr:]
    scores = train_probe(htr, ytr, 256, hte, yte)
    acc256 = float((scores.argmax(-1) == yte).float().mean())
    # rank the true value among the episode's 8 candidate values
    sc = scores.gather(1, cte)
    true_idx = (cte == yte[:, None]).float().argmax(-1)
    acc8 = float((sc.argmax(-1) == true_idx).float().mean())

    # --- induction
    n_seq, half = 512, 32
    ids = make_induction(n_seq, half, gen)
    with torch.no_grad():
        h = hidden(model, ids.to(device))[:, half:].reshape(-1, model.cfg.d).cpu()
    y = ids[:, :half].reshape(-1)
    n = h.shape[0]
    perm = torch.randperm(n, generator=gen)
    tr, te = perm[: int(0.8 * n)], perm[int(0.8 * n):]
    scores = train_probe(h[tr], y[tr], 256, h[te], y[te])
    acc_ind = float((scores.argmax(-1) == y[te]).float().mean())
    return {"fact_acc256": acc256, "fact_acc8": acc8, "induction_acc": acc_ind,
            "fact_chance256": 1 / 256, "fact_chance8": 1 / 8, "induction_chance": 1 / 256}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="ark")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="probe_repr.json")
    args = ap.parse_args()

    variants = ["softmax", "hybrid", "ark"] if args.all else [args.variant]
    corpus = ByteCorpus("train", args.seq)
    common = dict(vocab=256, d=args.d, layers=args.layers, heads=args.heads,
                  kv_heads=args.kv_heads, head_dim=args.head_dim, seq=args.seq,
                  target_linear=0.9, alignment_weight=0.01, num_aux_queries=1, lora_rank=4)
    target = count_params(ArkLM(Cfg(**common, mode="ark")))
    rows = []
    for variant in variants:
        torch.manual_seed(0)
        cfg = Cfg(**common, mode=variant)
        model = build_matched(cfg, target).to(args.device)
        gen = torch.Generator().manual_seed(42)
        t0 = time.time()
        train_lm(model, corpus, args.steps, args.batch, args.lr, args.device, variant, gen)
        r = run_probe(model, args.device)
        r.update({"variant": variant, "params": count_params(model),
                  "steps": args.steps, "train_seconds": time.time() - t0})
        rows.append(r)
        print(json.dumps(r), flush=True)
    with open(os.path.join(HERE, args.out), "w") as f:
        json.dump(rows, f, indent=1)
    print("wrote", os.path.join(HERE, args.out))


if __name__ == "__main__":
    main()
