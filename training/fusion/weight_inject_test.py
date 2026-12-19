"""Hermetic gates for training/fusion/weight_inject.py.

Run: ~/.venvs/rebar-gpu/bin/python training/fusion/weight_inject_test.py

Four claims are checked, each one a way the mechanism could be silently
inert rather than wrong:

1. identity at init: with the context written but the heads at zero, an
   injected linear returns exactly what the base linear returns;
2. live gradient: after one backward, some injector parameter has a nonzero
   gradient.  A branch that zero-inits its last projection AND its gate
   fails this, which is what the shipped CrossFusion does;
3. rank: the svmod delta is at most rank r, by construction;
4. fast-weight shape: the zero-parameter Wf is symmetric positive
   semidefinite, since it is a Gram matrix of the memory rows.
"""
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adapter import CrossFusion  # noqa: E402
from weight_inject import TARGETS, WeightInjector  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
D, H, LAYERS, M = 32, 64, 2, 6


class _MLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.w3 = nn.Linear(d, h, bias=False)

    def forward(self, x):
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class _Blk(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp = _MLP(d, h)


class _Base(nn.Module):
    """The attribute surface WeightInjector needs, and nothing else."""

    def __init__(self, d=D, h=H, layers=LAYERS):
        super().__init__()
        self.d = d
        self.blocks = nn.ModuleList([_Blk(d, h) for _ in range(layers)])


def _ctx(base, b=4):
    return torch.randn(b, M, base.d, device=DEV)


def _x(base, b=4, t=5):
    return torch.randn(b, t, base.d, device=DEV)


def _probe(mod, base, b=4, t=5):
    """An input the wrapped linear can actually consume."""
    return torch.randn(b, t, mod.in_features, device=DEV)


def _wrap(base, kind, **kw):
    """Build the injector, then move the whole tree: the wrapped linears live
    in base.blocks, so the injector's own .to() does not reach them."""
    inj = WeightInjector(base, kind, **kw)
    inj.to(DEV)
    base.to(DEV)
    return inj


def check_identity(kind, targets=TARGETS):
    torch.manual_seed(0)
    base = _Base().to(DEV)
    blk = base.blocks[0]
    mods = {"qkv": blk.qkv, "out": blk.out, "w1": blk.mlp.w1,
            "w2": blk.mlp.w2}
    xs = {t: _probe(mods[t], base) for t in TARGETS}
    want = {t: mods[t](xs[t]) for t in TARGETS}
    inj = _wrap(base, kind, r=2, targets=targets, gen_rank=4)
    inj.set_context(_ctx(base))
    blk = base.blocks[0]
    got = {"qkv": blk.qkv(xs["qkv"]), "out": blk.out(xs["out"]),
           "w1": blk.mlp.w1(xs["w1"]), "w2": blk.mlp.w2(xs["w2"])}
    for t in targets:
        assert torch.equal(got[t], want[t]), (kind, t, "not identity at init")


def check_gradient(kind, targets=TARGETS):
    torch.manual_seed(0)
    base = _Base().to(DEV)
    inj = _wrap(base, kind, r=2, targets=targets, gen_rank=4)
    inj.set_context(_ctx(base))
    x = _x(base)
    loss = (base.blocks[0].out(x) ** 2).sum() + (base.blocks[1].qkv(x) ** 2).sum()
    loss.backward()
    total = sum(float(p.grad.abs().sum()) for p in inj.parameters()
                if p.grad is not None)
    assert total > 0, (kind, "injector has no gradient: dead at init")


def check_rank():
    torch.manual_seed(0)
    base = _Base().to(DEV)
    inj = _wrap(base, "svmod", r=3, targets=("out",), gen_rank=4)
    inj.set_context(_ctx(base))
    lin = base.blocks[0].out
    # delta(x) = ((x U) * s) V^T  ->  delta matrix = U diag(s) V^T.
    # The spectrum is zero at init (identity), so exercise the bound with a
    # spectrum that is not.
    lin.s = torch.randn(1, 3, device=DEV)
    delta = (lin.U * lin.s[0]) @ lin.V.T
    rank = torch.linalg.matrix_rank(delta, tol=1e-5)
    assert rank <= 3, rank
    assert rank > 0, "delta is zero for a nonzero spectrum"


def check_fastw():
    torch.manual_seed(0)
    base = _Base().to(DEV)
    inj = _wrap(base, "fastw", r=2, targets=TARGETS, gen_rank=4)
    inj.set_context(_ctx(base))
    wf = base.blocks[0].out.Wf[0]
    assert torch.allclose(wf, wf.T, atol=1e-5), "Wf is not symmetric"
    assert float(torch.linalg.eigvalsh(wf).min()) > -1e-4, "Wf is not PSD"


def check_fastkv():
    """The key/value memory is identity at init, alive after one step, and
    actually associative: a stored key reads back its latest value."""
    torch.manual_seed(0)
    base = _Base().to(DEV)
    # identity at init (the wrapped linear with a zero delta)
    torch.manual_seed(0)
    base = _Base().to(DEV)
    mods = {"qkv": base.blocks[0].qkv, "out": base.blocks[0].out,
            "w1": base.blocks[0].mlp.w1, "w2": base.blocks[0].mlp.w2}
    xs = {t: torch.randn(4, 5, m.in_features, device=DEV)
          for t, m in mods.items()}
    want = {t: m(xs[t]) for t, m in mods.items()}
    inj = _wrap(base, "fastkv", r=2, targets=TARGETS, gen_rank=4)
    inj.set_context(_ctx(base))
    got = {"qkv": base.blocks[0].qkv(xs["qkv"]),
           "out": base.blocks[0].out(xs["out"]),
           "w1": base.blocks[0].mlp.w1(xs["w1"]),
           "w2": base.blocks[0].mlp.w2(xs["w2"])}
    for t in TARGETS:
        assert torch.allclose(got[t], want[t], atol=1e-6), (t, "not identity")
    # gradient
    inj.set_context(_ctx(base))
    loss = base.blocks[0].out(_x(base)).pow(2).sum()
    loss.backward()
    total = sum(float(p.grad.abs().sum()) for p in inj.parameters()
                if p.grad is not None)
    assert total > 0, "fastkv injector has no gradient"
    # association: with beta saturated the last written key reads its value
    torch.manual_seed(1)
    base = _Base().to(DEV)
    inj = _wrap(base, "fastkv", r=8, targets=("out",), gen_rank=4)
    fk = inj.fastkv["L0_out"]
    with torch.no_grad():
        fk.v_proj.weight.normal_(0, 0.5)
        mem = _ctx(base, b=1)
        W = fk(mem)                                   # (1, out, in)
        k = fk.k_proj(mem) @ fk.k_basis
        k = torch.nn.functional.normalize(k, dim=-1)
        v = fk.v_proj(mem) @ fk.v_basis
        got = torch.einsum("boi,bmi->bmo", W, k)
        err = float((got - v).abs().max())
    assert err < 0.1, ("delta rule does not store the associations", err)


def check_crossfusion_init():
    """Documents the shipped cross path's dead init and the one-line fix."""
    torch.manual_seed(0)
    cf = CrossFusion(D, heads=2).to(DEV)
    x = torch.randn(1, 4, D, device=DEV)
    mem = torch.randn(1, M, D, device=DEV)
    cf(x, mem).sum().backward()
    dead_proj = float(cf.o.weight.grad.abs().sum())
    dead_gate = float(cf.gate.grad.abs().sum())
    assert dead_proj == 0 and dead_gate == 0, (dead_proj, dead_gate)
    cf2 = CrossFusion(D, heads=2).to(DEV)
    cf2.gate.data.fill_(1.0)
    cf2(x, mem).sum().backward()
    assert float(cf2.o.weight.grad.abs().sum()) > 0, "gate fix did not help"


def main():
    for kind in ("bias", "film", "svmod", "dynlora", "fastw"):
        check_identity(kind)
        check_gradient(kind)
        print("ok", kind)
    check_rank()
    print("ok rank")
    check_fastw()
    print("ok fastw")
    check_fastkv()
    print("ok fastkv")
    check_crossfusion_init()
    print("ok crossfusion-init")
    print("all weight-injection gates pass")


if __name__ == "__main__":
    main()
