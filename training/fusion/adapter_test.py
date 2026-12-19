"""Hermetic gates for the injector variants in training/fusion/adapter.py.

A tiny stand-in stack, so this needs no arm checkpoint and no GPU. It pins
the properties the study relies on:

- every zero-gated variant is the base at initialisation (bit for bit);
- the gates that are supposed to move have non-zero gradients after one
  backward, and the shipped CrossFusion's double zero-init does not;
- a weight-space delta is per-example: changing one row's memory changes
  only that row's logits;
- install_lora is idempotent (a second adapter must not rewrap it).

Run: python training/fusion/adapter_test.py
"""
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from adapter import (FusionAdapter, LoRALinear, install_lora)  # noqa: E402

FAILS = []
D = 16
V = 260


def gate(name, ok, note=""):
    print("  %-58s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        print("       " + str(note)[:200])


class FakeMLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w1 = nn.Linear(d, 4 * d, bias=False)
        self.w2 = nn.Linear(4 * d, d, bias=False)
        self.w3 = nn.Linear(d, 4 * d, bias=False)

    def forward(self, x):
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class FakeBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp = FakeMLP(d)

    def forward(self, x, *a, **kw):
        y = x + self.out(x)
        y = y + self.mlp(y)
        return y, None, None


class FakeBase(nn.Module):
    def __init__(self, d=D, layers=2):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList([FakeBlock(d) for _ in range(layers)])
        self.head = nn.Linear(d, V, bias=False)

    def forward(self, ids, emb_override=None, **kw):
        x = self.emb(ids) if emb_override is None else emb_override
        for blk in self.blocks:
            x = blk(x)[0]
        return self.head(x), None


def fresh():
    torch.manual_seed(0)
    base = FakeBase()
    for p in base.parameters():
        p.requires_grad_(False)
    return base


def run(mode, **kw):
    base = fresh()
    ad = FusionAdapter(base, mode=mode, m=8, enc_layers=1, lora_r=4,
                       cross_layers=[1] if mode in ("cross", "cross_copy") else None,
                       **kw)
    ids = torch.randint(0, V, (3, 12))
    cids = torch.randint(0, V, (3, 20))
    cmask = torch.ones_like(cids, dtype=torch.bool)
    return ad, base, ids, cids, cmask


def test_identity():
    for mode in ("prompt", "film", "steer", "lowrank", "cross", "cross_copy"):
        ad, base, ids, cids, cmask = run(mode)
        ad.eval()
        with torch.no_grad():
            base_out = fresh()(ids)[0]
        with torch.no_grad():
            kw = {} if mode == "prompt" else {"ctx_ids": cids, "ctx_mask": cmask}
            out = ad(ids, **kw)
        gate("%s is the base at init" % mode,
             torch.allclose(out, base_out, atol=1e-6),
             (out - base_out).abs().max())


def test_gradients():
    for mode, must in (("film", True), ("steer", True), ("lowrank", True),
                       ("cross", False)):
        ad, base, ids, cids, cmask = run(mode)
        ad.train()
        out = ad(ids, ctx_ids=cids, ctx_mask=cmask)
        loss = out.pow(2).mean()
        loss.backward()
        if mode == "film":
            g = ad.film.gate.grad.abs().sum()
        elif mode == "steer":
            g = ad.steer.gate.grad.abs().sum()
        elif mode == "lowrank":
            g = ad.deltas[0].scale.weight.grad.abs().sum()
        else:
            g = (ad.cross[0].gate.grad.abs().sum()
                 + ad.cross[0].o.weight.grad.abs().sum())
        gate("%s gate gradient non-zero=%s" % (mode, must),
             bool((g > 0) == must), g)


def test_per_row_delta():
    ad, base, ids, cids, cmask = run("lowrank")
    with torch.no_grad():
        ad.deltas[0].scale.weight.normal_(0, 0.1)
        out1 = ad(ids, ctx_ids=cids, ctx_mask=cmask)
        c2 = cids.clone()
        c2[1] = torch.randint(0, V, c2[1].shape)
        out2 = ad(ids, ctx_ids=c2, ctx_mask=cmask)
    diff = (out1 - out2).abs().amax(dim=(1, 2))
    gate("lowrank: memory change touches only its row",
         bool(diff[1] > 1e-4 and diff[0] == 0 and diff[2] == 0), diff)


def test_lora_idempotent():
    base = fresh()
    install_lora(base, 4)
    a = base.blocks[0].qkv
    install_lora(base, 4)
    gate("install_lora is idempotent",
         a is base.blocks[0].qkv and isinstance(a, LoRALinear))


def test_shared_base_not_reentrant():
    """Two adapters on one base share the block hook chain: the older
    adapter's stale `mem` is read when the newer one runs. Serving must give
    each session its own base (or pass memory per call), never share one."""
    base = fresh()
    a1 = FusionAdapter(base, mode="film", m=8, enc_layers=1, lora_r=0)
    a2 = FusionAdapter(base, mode="film", m=8, enc_layers=1, lora_r=0)
    for ad in (a1, a2):
        with torch.no_grad():
            ad.film.gate.fill_(1.0)
            ad.film.offset.normal_(0, 1.0)
    ids = torch.randint(0, V, (2, 6))
    cB = torch.randint(0, V, (2, 10))
    mask = torch.ones_like(cB, dtype=torch.bool)
    with torch.no_grad():
        out1 = a2(ids, ctx_ids=cB, ctx_mask=mask)
        a1(ids, ctx_ids=torch.randint(0, V, (2, 10)), ctx_mask=mask)
        out2 = a2(ids, ctx_ids=cB, ctx_mask=mask)
    gate("shared base: second adapter reads the first's stale memory",
         not torch.equal(out1, out2),
         (out1 - out2).abs().max())


def main():
    test_identity()
    test_gradients()
    test_per_row_delta()
    test_lora_idempotent()
    test_shared_base_not_reentrant()
    if FAILS:
        print("ADAPTER-TEST-FAIL %d" % len(FAILS))
        return 1
    print("ADAPTER-TEST-DONE 0 fail")
    return 0


if __name__ == "__main__":
    sys.exit(main())
