"""Context-conditioned weight and bias injection for the Rebar core.

The organ hands the core a payload (facts, spans, record values).  The
question here is *where* that payload enters the network:

    prompt   as bytes in the sequence                     (baseline)
    hidden   as extra activations (CrossFusion, gated, prefix)
    weights  by letting a small network write the model's own
             weights or biases for the duration of one request

This module implements the third family.  Every variant shares one memory
encoder, one generator trunk and one target set, so a comparison between
variants is a comparison of *what the generator is allowed to write*, not of
how much capacity the encoder has.

Variants (all identity at init, so step 0 equals the frozen arm):

    bias     y = Wx + b(ctx)                      an output bias per module
    film     y = (1+g(ctx)) * Wx + s(ctx)         diagonal row scale + shift
    svmod    y = Wx + U diag(s(ctx)) V^T x        dynamic low-rank, learned
                                                 bases U, V, generated spectrum
    dynlora  y = Wx + (x A(ctx)^T) B(ctx)^T       both factors generated
    fastw    y = Wx + x Wf(ctx)                   Wf = sum_m k_m v_m^T, the
                                                 delta-rule / fast-weight form

Identity at init is not enough to make a branch trainable.  If the gate and
the last projection are both zero, then y = 0, dL/d(proj) = gate * upstream
* ... = 0 and dL/d(gate) = upstream * y = 0: the branch is frozen forever.
So every variant here zero-inits only the last projection and keeps the gate
at one, which is the LoRA convention (B zero, A random) applied to a gate.
``gate_warmup`` additionally scales the delta by min(1, step/warmup) so the
first steps are spent fitting the encoder before the weights move.

Serving cost, in one line: ``set_context`` runs once per request, and what
it produces is a per-layer tensor the size of the targeted weights.  A
production decoder can add it into a private copy of those weights once and
then run the unmodified matmuls, so the per-token cost is zero and the cost
is in memory (one extra copy of the targeted weights per live session) and
in the prefill-time delta computation.  The batched einsum forms below exist
because training needs one delta per row of the batch, which a per-session
weight copy cannot express.
"""
import torch
import torch.nn as nn

#: modules the injector can wrap, by attribute path on a block
TARGETS = ("qkv", "out", "w1", "w2")


def resolve(blk, name):
    if name in ("qkv", "out"):
        return getattr(blk, name)
    if name in ("w1", "w2", "w3"):
        return getattr(blk.mlp, name)
    raise KeyError(name)


def replace(blk, name, mod):
    if name in ("qkv", "out"):
        setattr(blk, name, mod)
    else:
        setattr(blk.mlp, name, mod)


class InjectedLinear(nn.Module):
    """A frozen base linear plus a context-generated delta.

    The delta slots (``b``, ``g``, ``s``, ``A``, ``B``, ``Wf``) are plain
    attributes written by :class:`WeightInjector` before each forward.  They
    hold no parameters of their own apart from the shared low-rank bases of
    ``svmod``, which are what the generated spectrum multiplies.
    """

    def __init__(self, base, kind, r=4):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.kind = kind
        self.r = r
        self.in_f = base.in_features
        self.out_f = base.out_features
        if kind == "svmod":
            # U spans the input side, V the output side; the generated
            # spectrum is the only thing the context controls.
            self.U = nn.Parameter(torch.randn(self.in_f, r) / (self.in_f ** 0.5))
            self.V = nn.Parameter(torch.randn(self.out_f, r) / (self.out_f ** 0.5))
        self.clear()

    def clear(self):
        self.b = self.g = self.s = self.A = self.B = self.Wf = None

    # the wrapper is installed before LoRA, which reads these off whatever it
    # wraps: delegate so ``install_lora`` can stack on top of an injection.
    @property
    def in_features(self):
        return self.in_f

    @property
    def out_features(self):
        return self.out_f

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        if self.kind == "bias":
            if self.b is not None:
                y = y + self.b[:, None, :]
        elif self.kind == "film":
            if self.g is not None:
                y = y * (1.0 + self.g[:, None, :]) + self.s[:, None, :]
        elif self.kind == "svmod":
            if self.s is not None:
                t = torch.einsum("bti,ir->btr", x, self.U)
                y = y + torch.einsum("btr,or->bto", t * self.s[:, None, :],
                                    self.V)
        elif self.kind == "dynlora":
            if self.A is not None:
                t = torch.einsum("bti,bri->btr", x, self.A)
                y = y + torch.einsum("btr,bor->bto", t, self.B)
        elif self.kind == "fastw":
            if self.Wf is not None:
                y = y + torch.einsum("bti,bio->bto", x, self.Wf)
        return y

    def extra_repr(self):
        return "kind=%s r=%d in=%d out=%d" % (
            self.kind, self.r, self.in_f, self.out_f)


class ContextGen(nn.Module):
    """Pooled memory -> one delta per targeted module.

    The map from the context vector to a delta is a rank-``b`` bottleneck,
    not a full linear layer: a ``Linear(d, dim)`` head would carry more
    parameters than the arm it writes into and the experiment would measure
    the generator, not the pathway.  ``b`` is the knob the capacity sweep
    turns.
    """

    def __init__(self, d, specs, b=8):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.down = nn.ModuleDict()
        self.up = nn.ModuleDict()
        self.gates = nn.ParameterDict()
        for name, (kind, in_f, out_f, r) in specs.items():
            if kind == "bias":
                dim = out_f
            elif kind == "film":
                dim = 2 * out_f
            elif kind == "svmod":
                dim = r
            elif kind == "dynlora":
                dim = r * in_f + out_f * r
            elif kind == "fastw":
                dim = 1
            else:
                raise KeyError(kind)
            self.down[name] = nn.Linear(d, b, bias=False)
            head = nn.Linear(b, dim)
            # LoRA convention: last projection zero, everything upstream
            # untouched, so the delta is exactly zero at init and its
            # gradient is not.
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            if kind == "dynlora":
                # the second factor is the zero one; the first must be
                # random or both gradients vanish (dL/dA = B^T... = 0 when
                # B = 0).
                # rows are outputs: the A rows get noise, the B rows stay zero
                nn.init.normal_(head.weight[:r * in_f], std=0.02)
            self.up[name] = head
            self.gates[name] = nn.Parameter(torch.ones(1))

    def forward(self, c):
        h = self.trunk(c)
        out = {}
        for name in self.up:
            z = torch.nn.functional.gelu(self.down[name](h))
            out[name] = self.up[name](z) * self.gates[name]
        return out


class WeightInjector(nn.Module):
    """Installs :class:`InjectedLinear` wrappers and writes their deltas.

    ``kind`` selects the variant, ``targets`` the modules, ``layers`` which
    blocks.  ``gate_warmup`` is a step count, not a parameter: until it is
    reached the delta is scaled by step/warmup.
    """

    def __init__(self, base, kind, r=4, targets=TARGETS, layers=None,
                 gate_warmup=0, gen_rank=8):
        super().__init__()
        self.kind = kind
        self.r = r
        self.warmup = int(gate_warmup)
        self.scale = 1.0
        layers = list(range(len(base.blocks))) if layers is None else layers
        # plain dict, not a ModuleDict: the wrapped linears already live in
        # base.blocks, and registering them a second time would duplicate
        # every parameter in the state dict.
        self.lins = {}
        specs = {}
        for li in layers:
            blk = base.blocks[li]
            for t in targets:
                mod = resolve(blk, t)
                if kind == "fastw" and mod.in_features != mod.out_features:
                    # a fast-weight delta is (in, out); the zero-parameter
                    # form only exists when both sides are the hidden width
                    continue
                name = "L%d_%s" % (li, t)
                wrapped = InjectedLinear(mod, kind, r)
                replace(blk, t, wrapped)
                self.lins[name] = wrapped
                specs[name] = (kind, mod.in_features, mod.out_features, r)
        self.gen = ContextGen(base.d, specs, b=gen_rank)
        self._names = list(specs)

    def set_warm(self, step):
        if self.warmup <= 0:
            self.scale = 1.0
        else:
            self.scale = min(1.0, float(step) / self.warmup)

    def set_context(self, mem):
        """mem: (B, M, d) memory tokens. Writes every delta for this batch."""
        c = mem.mean(1)
        out = self.gen(c)
        for name in self._names:
            lin = self.lins[name]
            lin.clear()
            h = out[name] * self.scale
            if self.kind == "bias":
                lin.b = h
            elif self.kind == "film":
                lin.g, lin.s = h[:, :lin.out_f], h[:, lin.out_f:]
            elif self.kind == "svmod":
                # bounded spectrum: an unbounded delta at rank r is a full
                # weight rewrite and diverges within a few steps
                lin.s = torch.tanh(h)
            elif self.kind == "dynlora":
                lin.A = h[:, :self.r * lin.in_f].view(-1, self.r, lin.in_f)
                lin.B = h[:, self.r * lin.in_f:].view(-1, lin.out_f, self.r)
            elif self.kind == "fastw":
                lin.Wf = h.view(-1, 1, 1) * torch.einsum(
                    "bmi,bmo->bio", mem, mem)

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]
