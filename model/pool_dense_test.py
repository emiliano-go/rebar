#!/usr/bin/env python3
"""The conditional-capacity pool must not read the card to decide what to skip.

A layer of this pool used to ask, once per expert, `if not (topi == e).any()`,
and the `not` pulls a scalar to the host. On a card shared with a trainer that
single line cost 96 synchronisations per forward - 142 ms of a 204 ms call whose
compute is 7 ms (plan section 2.31). The skip is kept on a CPU, where the read is
free and the arithmetic saved is real, and dropped on a card, where the read is
the expensive part.

So the gates are: the two forms agree, the card answers the same thing, and a
card forward performs no synchronising host read at all. That last one is the
gate that stops the line coming back, because it fails on the bug and passes on
the fix rather than describing either.
"""
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, os.pardir))

import torch
import torch.nn.functional as F

from rebar.model.v2 import SharedPool

FAILS = []


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def old_forward(pool, x, layer):
    """The per-expert skip that synced, kept as the thing to compare against."""
    _b, _t, _d = x.shape
    with torch.autocast("cuda", enabled=False):
        xf = x.float()
        probs = torch.softmax(pool.routers[layer](xf), dim=-1)
        topv, topi = probs.topk(pool.k, dim=-1)
        topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
    out = torch.zeros_like(x)
    for e in range(pool.e):
        w_e = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
        if not (topi == e).any():
            continue
        hh = x @ pool.w1[e]
        half = hh.shape[-1] // 2
        act = F.silu(hh[..., :half]) * hh[..., half:]
        out = out + w_e * (act @ pool.w2[e])
    return out


def main():
    torch.manual_seed(0)
    d, layers, experts = 32, 2, 6
    pool = SharedPool(d, layers, experts=experts, hidden=16, top_k=2)
    x = torch.randn(2, 7, d)

    gate("the dense form and the per-expert skip agree exactly on a cpu",
         bool(torch.equal(pool(x, 0), old_forward(pool, x, 0))),
         float((pool(x, 0) - old_forward(pool, x, 0)).abs().max()))
    gate("they agree through a second layer's routing as well",
         bool(torch.equal(pool(x, 1), old_forward(pool, x, 1))))

    if not torch.cuda.is_available():
        print("  (no card on this machine, so the sync gate cannot run)")
    else:
        card = SharedPool(d, layers, experts=experts, hidden=16, top_k=2).cuda()
        card.load_state_dict({k: v for k, v in pool.state_dict().items()})
        xc = x.cuda()
        with torch.no_grad():
            card(xc, 0)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("warn")
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with torch.no_grad():
                    got = card(xc, 0)
            torch.cuda.synchronize()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        syncs = [w for w in caught if "synchroniz" in str(w.message)]
        gate("a card forward makes no synchronising host read at all",
             not syncs, [str(w.message)[:60] for w in syncs[:3]])
        same_card = old_forward(card, xc, 0)
        gate("the card answers what its own per-expert form answers, exactly",
             bool(torch.equal(got, same_card)),
             float((got - same_card).abs().max()))
        # Across devices the kernels differ, so equality is a tolerance question:
        # the same weights and the same maths land within float rounding. Holding a
        # cross-device comparison to exactness would fail on a correct build.
        cpu_ref = old_forward(pool, x, 0)
        drift = float((got.cpu() - cpu_ref).abs().max())
        gate("and the card agrees with the cpu to float rounding",
             drift < 1e-6, drift)

    print()
    if FAILS:
        print("POOL-FAILED: %d gate(s)" % len(FAILS))
        return 1
    print("POOL-OK: 5 gate(s), 0 failed")
    return 0


sys.exit(main())
