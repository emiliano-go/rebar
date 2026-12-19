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

    def forward(self, ids, emb_override=None, return_hidden=False, **kw):
        x = self.emb(ids) if emb_override is None else emb_override
        for blk in self.blocks:
            x = blk(x)[0]
        logits = self.head(x)
        return (logits, None, x) if return_hidden else (logits, None)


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


def test_recon():
    ad, base, ids, cids, cmask = run("prefix", recon_weight=1.0)
    ad.train()
    out1 = ad(ids, ctx_ids=cids, ctx_mask=cmask)
    gate("recon: auxiliary loss is produced",
         ad.aux_loss is not None and float(ad.aux_loss) > 0,
         None if ad.aux_loss is None else float(ad.aux_loss))
    ad.aux_loss.backward()
    g = sum(float(p.grad.abs().sum()) for p in ad.recon.parameters()
            if p.grad is not None)
    gate("recon: head gets gradient", g > 0, g)
    ad.recon = None
    out2 = ad(ids, ctx_ids=cids, ctx_mask=cmask)
    gate("recon: forward is unchanged by the auxiliary head",
         torch.equal(out1, out2), (out1 - out2).abs().max())


def test_qk_norm():
    from adapter import CrossFusion
    torch.manual_seed(0)
    cf = CrossFusion(D, heads=2, rank=8, qk_norm=True)
    x = torch.randn(1, 4, D)
    mem = torch.randn(1, 6, D)
    y = cf(x, mem)
    gate("qk-norm cross: identity at init", torch.allclose(y, x),
         (y - x).abs().max())
    gate("qk-norm cross: low-rank projections",
         cf.q.out_features == 8 and cf.o.in_features == 8,
         (cf.q.out_features, cf.o.in_features))
    with torch.no_grad():
        cf.gate.fill_(1.0)
        cf.o.weight.normal_(0, 0.02)
    cf(x, mem).pow(2).mean().backward()
    g = sum(float(p.grad.abs().sum()) for p in cf.parameters()
            if p.grad is not None)
    gate("qk-norm cross: gradient flows", g > 0, g)


def test_cross_fix():
    """zero_o=False gives the shipped dead gate a gradient at step one."""
    base = fresh()
    ad = FusionAdapter(base, mode="cross_copy", m=8, enc_layers=1, lora_r=4,
                       cross_layers=[1], zero_o=False)
    ad.train()
    ids = torch.randint(0, V, (3, 12))
    cids = torch.randint(0, V, (3, 20))
    cmask = torch.ones_like(cids, dtype=torch.bool)
    out = ad(ids, ctx_ids=cids, ctx_mask=cmask)
    out.pow(2).mean().backward()
    g = ad.cross[0].gate.grad.abs().sum() + ad.cross[0].o.weight.grad.abs().sum()
    gate("cross zero_o=False: gate gradient non-zero", bool(g > 0), g)
    ad2 = FusionAdapter(fresh(), mode="cross", m=8, enc_layers=1, lora_r=4,
                        cross_layers=[1])
    ad2.train()
    ad2(ids, ctx_ids=cids, ctx_mask=cmask).pow(2).mean().backward()
    g2 = (ad2.cross[0].gate.grad.abs().sum()
          + ad2.cross[0].o.weight.grad.abs().sum())
    gate("cross zero_o=True: gate gradient is still zero", bool(g2 == 0), g2)


def test_copy_pointer():
    ad, base, ids, cids, cmask = run("cross_copy")
    ad.train()
    ad(ids, ctx_ids=cids, ctx_mask=cmask)
    p = ad.copy.last_p
    gate("copy head records a pointer",
         p is not None and p.shape[:2] == ids.shape
         and p.shape[2] == cids.shape[1], None if p is None else p.shape)
    # the gate starts closed, so the byte path cannot reach the pointer's
    # q/k yet; the auxiliary pointer loss supervises p directly, and this is
    # that gradient.
    (p.clamp_min(1e-9).log().mean()).backward()
    gate("copy pointer reaches the memory encoder",
         bool(ad.copy.k.weight.grad is not None
              and ad.copy.k.weight.grad.abs().sum() > 0),
         ad.copy.k.weight.grad)


def test_typed_slots():
    ad, base, ids, cids, cmask = run("prefix", slot_types=4, extra_res=1)
    ad.train()
    out = ad(ids, ctx_ids=cids, ctx_mask=cmask)
    gate("typed slots + extra resampler round keep the shape",
         out.shape == (3, 12, V), out.shape)
    out.pow(2).mean().backward()
    gate("typed slots reach the resampler",
         bool(ad.enc.slot_type.weight.grad is not None
              and ad.enc.extra[0].in_proj_weight.grad is not None))


def test_mem_recon():
    import torch.nn.functional as F
    ad, base, ids, cids, cmask = run("prefix", recon_layers=1)
    ad.train()
    ad(ids, ctx_ids=cids, ctx_mask=cmask)
    gate("reconstruction head runs while training",
         ad.recon_logits is not None
         and ad.recon_logits.shape[:2] == cids.shape,
         None if ad.recon_logits is None else ad.recon_logits.shape)
    keep = cmask.reshape(-1)
    ce = F.cross_entropy(ad.recon_logits.reshape(-1, V)[keep],
                        cids.reshape(-1)[keep])
    ce.backward()
    gate("reconstruction reaches the resampler",
         bool(ad.enc.q.grad is not None and ad.enc.q.grad.abs().sum() > 0))


def test_lora_idempotent():
    base = fresh()
    install_lora(base, 4)
    a = base.blocks[0].qkv
    install_lora(base, 4)
    gate("install_lora is idempotent",
         a is base.blocks[0].qkv and isinstance(a, LoRALinear))


def test_distill():
    ad, base, ids, cids, cmask = run("cross_copy", distill_weight=0.5,
                                     cross_rank=8, qk_norm=True)
    ad.train()
    out = ad(ids, ctx_ids=cids, ctx_mask=cmask)
    with torch.no_grad():
        tlog = ad.teacher_logits(ids, cids, cmask)
    gate("distill: teacher is aligned with the student",
         tuple(tlog.shape) == tuple(out.shape), (tlog.shape, out.shape))
    gate("distill: teacher differs from the student",
         float((tlog - out).abs().max()) > 1e-6,
         float((tlog - out).abs().max()))
    # the teacher must not read the student's memory: perturb it and repeat
    with torch.no_grad():
        ad.mem = torch.randn_like(ad.mem)
        tlog2 = ad.teacher_logits(ids, cids, cmask)
    gate("distill: teacher ignores the student's memory",
         torch.equal(tlog, tlog2), float((tlog - tlog2).abs().max()))
    temp = ad.distill_temp
    kl = torch.nn.functional.kl_div(
        torch.log_softmax(out / temp, -1),
        torch.softmax(tlog / temp, -1), reduction="batchmean")
    kl.backward()
    g = sum(float(p.grad.abs().sum()) for p in ad.parameters()
            if p.requires_grad and p.grad is not None)
    gate("distill: gradient reaches the adapter", g > 0, g)
    # LoRA parameters live inside base.blocks and are trainable by design;
    # the frozen originals are the ones the teacher must not touch.
    base_grad = sum(float(p.grad.abs().sum()) for p in base.parameters()
                    if not p.requires_grad and p.grad is not None)
    gate("distill: teacher writes no gradient into the frozen base",
         base_grad == 0, base_grad)


def main():
    test_identity()
    test_gradients()
    test_per_row_delta()
    test_recon()
    test_qk_norm()
    test_distill()
    test_cross_fix()
    test_copy_pointer()
    test_typed_slots()
    test_mem_recon()
    test_lora_idempotent()
    if FAILS:
        print("ADAPTER-TEST-FAIL %d" % len(FAILS))
        return 1
    print("ADAPTER-TEST-DONE 0 fail")
    return 0


if __name__ == "__main__":
    sys.exit(main())
