"""SGAT-Pool: many single-neuron linear experts, product top-k, low-dim routing.

A drop-in replacement for Rebar's SharedPool (model/v2.py, `forward(x, layer)`)
with the same total parameter budget. Each expert is one linear neuron:
`y_i = (x . win_i) * wout_i`, with no nonlinearity. Neurons are addressed by a
product key: neuron (i0, i1) is the pair of a subkey from group 0 and a subkey
from group 1, so the gating network stores G*M subkeys instead of G^?=N full
keys. The gate score of a neuron is the product of its groups' softmax
probabilities; the top-k neurons by that product are activated and their
weights renormalised.

The router is deliberately low-dimensional:
  * entropy router  - features are [H, onehot(byte class)] where H is the
    entropy (nats) of softmax(x @ ent_proj) and the class is a learned
    codebook lookup on x (straight-through one-hot). Both projections are
    shared across layers; only a tiny per-layer query map is not.
  * hidden router   - the ablation: features are x @ P[layer], a low-rank
    projection of the full hidden state, at comparable router cost.

CPU only: the expert gather is plain indexing, no scatter and no host sync.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SGATPool(nn.Module):
    def __init__(self, d, n_layers, n_neurons, groups=2, top_k=8, key_rank=4,
                 router="entropy", ent_dim=8, class_dim=8, seed=0):
        super().__init__()
        assert groups in (1, 2), "product key is implemented for 1 or 2 groups"
        g = torch.Generator().manual_seed(seed)
        self.d, self.layers, self.groups, self.k = d, n_layers, groups, top_k
        # product key: a neuron is a tuple of one subkey per group, so the
        # number of neurons is m ** groups while only groups*m subkeys exist.
        self.m = int(round(n_neurons ** (1.0 / groups)))
        self.n = self.m ** groups
        self.router_kind = router

        def param(*shape, scale=0.02):
            return nn.Parameter(torch.randn(*shape, generator=g) * scale)

        self.win = param(self.n, d)
        self.wout = param(self.n, d)

        if router == "entropy":
            self.ent_proj = param(d, ent_dim)
            self.class_proj = param(d, class_dim)
            self.feat_dim = 1 + class_dim
            self.class_dim = class_dim
        elif router == "hidden":
            self.hidden_proj = param(n_layers, d, 16, scale=0.05)
            self.feat_dim = 16
        else:
            raise ValueError(router)

        # one query map per layer and group; subkeys shared across layers
        self.query = param(n_layers, groups, self.feat_dim, key_rank)
        self.keys = param(groups, key_rank, self.m)
        self.gain = nn.Parameter(torch.ones(n_layers, groups))
        self.bias = nn.Parameter(torch.zeros(n_layers, groups))

    # -- router -----------------------------------------------------------
    def features(self, x, layer):
        if self.router_kind == "entropy":
            p = torch.softmax(x @ self.ent_proj, dim=-1)
            h = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1, keepdim=True)
            soft = torch.softmax(x @ self.class_proj, dim=-1)
            hard = F.one_hot(soft.argmax(-1), self.class_dim).to(soft.dtype)
            cls = hard + soft - soft.detach()          # straight-through
            return torch.cat([h, cls], dim=-1)
        return x @ self.hidden_proj[layer]

    def group_probs(self, x, layer):
        f = self.features(x, layer)                     # (...,F)
        q = torch.einsum("...f,gfr->...gr", f, self.query[layer])
        logits = torch.einsum("...gr,grm->...gm", q, self.keys)
        logits = logits * self.gain[layer][:, None] + self.bias[layer][:, None]
        return torch.softmax(logits, dim=-1)            # (...,G,M)

    def route(self, x, layer):
        """Return (neuron ids, weights), both (..., k)."""
        probs = self.group_probs(x, layer)
        k = self.k
        if self.groups == 1:
            vals, idx = probs.topk(k, dim=-1)           # (...,1,k)
            vals, idx = vals[..., 0, :], idx[..., 0, :]
            return idx, vals / vals.sum(-1, keepdim=True)
        kk = min(k, self.m)        # a top-k product needs only top-k per group
        pv, pi = probs.topk(kk, dim=-1)                 # (...,G,kk)
        combo = pv[..., 0, :, None] * pv[..., 1, None, :]
        vals, idx = combo.reshape(*combo.shape[:-2], kk * kk).topk(k, dim=-1)
        a, b = idx // kk, idx % kk
        i0 = torch.gather(pi[..., 0, :], -1, a)
        i1 = torch.gather(pi[..., 1, :], -1, b)
        return i0 * self.m + i1, vals / vals.sum(-1, keepdim=True)

    # -- experts ----------------------------------------------------------
    def expert_out(self, x, ids, weights):
        win = self.win[ids]                            # (...,k,d)
        wout = self.wout[ids]
        coeff = (x.unsqueeze(-2) * win).sum(-1)         # (...,k)
        return ((coeff * weights).unsqueeze(-1) * wout).sum(-2)

    def forward(self, x, layer):
        ids, weights = self.route(x, layer)
        return self.expert_out(x, ids, weights)

    # -- bookkeeping ------------------------------------------------------
    def param_count(self):
        return sum(p.numel() for p in self.parameters())

    def split_count(self):
        experts = self.win.numel() + self.wout.numel()
        return {"experts": experts, "router": self.param_count() - experts,
                "total": self.param_count(), "neurons": self.n,
                "m_per_group": self.m, "groups": self.groups, "top_k": self.k}


def build_sgat(d, n_layers, budget, groups=2, top_k=8, key_rank=None,
               router="entropy", seed=0, router_cap=0.05):
    """Widest product-key pool that fits `budget` with a small router.

    For each width m the subkey rank r is the largest that still fits:
      total(m, r) = 2d*m**groups + G*m*r + L*G*F*r + fixed.
    Pools whose router would exceed `router_cap` of the budget are rejected,
    so the budget goes to neurons, not to a giant key bank.
    """
    best = None
    for m in range(1, 4096):
        probe = SGATPool(d, n_layers, m ** groups, groups=groups, top_k=top_k,
                         key_rank=1, router=router, seed=seed)
        base = probe.param_count()          # everything except the r>1 part
        per_r = groups * m + n_layers * groups * probe.feat_dim
        if base > budget:
            break
        r = key_rank if key_rank else 1 + (budget - base) // per_r
        if not key_rank:
            base_router = base - 2 * d * m ** groups
            cap = router_cap * budget
            if base_router > cap:
                continue
            r = max(1, min(r, 1 + int((cap - base_router) // per_r)))
        pool = SGATPool(d, n_layers, m ** groups, groups=groups, top_k=top_k,
                        key_rank=r, router=router, seed=seed)
        total = pool.param_count()
        router_params = total - pool.win.numel() - pool.wout.numel()
        if total <= budget and router_params <= router_cap * budget:
            if best is None or total > best.param_count():
                best = pool
    assert best is not None
    return best
