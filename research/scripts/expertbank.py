"""Spare, masked, low-rank experts for the sleep cycle.

Design source: arXiv 2606.03979v2 §3.2-3.3. Each sleep adds a low-rank expert to
a *slower* memory block so new knowledge gets its own parameters instead of
overwriting old ones, and the paper's implementation note says to allocate the
maximum count up front and **mask** it rather than change tensor shapes. This
module is that masked bank.

Two properties matter more than the arithmetic:

  inert      with nothing activated, the bank contributes exactly nothing --
             ``apply`` returns its input object unchanged, so output is
             bit-identical to a model that has no bank at all. Not "adds zero":
             no operation is performed.
  strict     the bank is only registered when it is built, so every checkpoint
             written before this module existed still loads with strict=True.

The mask is a parameter rather than a buffer so a future consolidation step can
train the gate itself; for now ``activate`` pins it to 1 and ``prune`` to 0.
"""

import math

import torch
import torch.nn as nn


class ExpertBank(nn.Module):
    """n_spare low-rank experts per block, all masked by default.

    Each expert is ``A (d, d_low)`` then ``B (d_low, d)``, applied residually:
    ``x + gate * (x @ A @ B)``. Cost per expert per block is
    ``d*d_low + d_low*d = 2*d*d_low``.
    """

    def __init__(self, d, layers, n_spare=4, d_low=32):
        super().__init__()
        if n_spare < 1:
            raise ValueError("a bank needs at least one spare expert")
        self.d = int(d)
        self.layers = int(layers)
        self.n_spare = int(n_spare)
        self.d_low = int(d_low)
        # Small random factors on both sides: a freshly activated expert must
        # change the output, or "activation is a no-op" would pass every test
        # while the bank did nothing.
        # A larger, B tiny. The paper's consolidation needs the student to start
        # EQUAL to the teacher, so a freshly activated expert must contribute
        # almost nothing; an earlier pair of scales (1/sqrt(d), 1/sqrt(d_low))
        # moved the logits by 53, which is not a starting point, it is an
        # accident. B stays non-zero so activation is still observable.
        a_scale = 1.0 / math.sqrt(self.d)
        b_scale = 1e-3
        self.a = nn.ParameterList(
            [nn.Parameter(torch.randn(self.n_spare, self.d, self.d_low) * a_scale)
             for _ in range(self.layers)])
        self.b = nn.ParameterList(
            [nn.Parameter(torch.randn(self.n_spare, self.d_low, self.d) * b_scale)
             for _ in range(self.layers)])
        self.gate = nn.Parameter(torch.zeros(self.n_spare))
        self._active: list[int] = []

    # ------------------------------------------------------------- the mask
    def activate(self, slot):
        """Unmask one spare expert across every block."""
        slot = int(slot)
        if not 0 <= slot < self.n_spare:
            raise IndexError("slot %d out of range for %d spares"
                             % (slot, self.n_spare))
        self._active = [slot]
        with torch.no_grad():
            self.gate.zero_()
            self.gate[slot] = 1.0

    def prune(self):
        """Re-mask everything -- the synaptic-pruning step of the paper."""
        self._active = []
        with torch.no_grad():
            self.gate.zero_()

    def active_slots(self):
        return list(self._active)

    # ------------------------------------------------------------ the work
    def apply(self, x, layer):
        """Residual contribution for one block. Identity when nothing is active."""
        if not self._active:
            return x
        y = None
        for slot in self._active:
            h = torch.einsum("btd,dk->btk", x, self.a[layer][slot])
            h = torch.einsum("btk,kd->btd", h, self.b[layer][slot])
            h = h * self.gate[slot]
            y = h if y is None else y + h
        return x + y

    # --------------------------------------------------------- accounting
    def params_per_expert(self):
        return 2 * self.d * self.d_low * self.layers

    def count(self):
        total = self.params_per_expert() * self.n_spare
        active = self.params_per_expert() * len(self._active)
        return {"active": active, "total": total,
                "spare_slots": self.n_spare, "active_slots": len(self._active)}


def build(model, n_spare=4, d_low=32):
    """Attach a masked bank to an existing model and return it.

    The bank is created on the model's device and in its dtype: a bank built on
    CPU while the model lives on CUDA fails at the first einsum with "mat2 is on
    cpu", which only shows up once a slot is activated.
    """
    d = int(getattr(model, "d"))
    ref = next(model.parameters())
    bank = ExpertBank(d, len(model.blocks), n_spare=n_spare, d_low=d_low)
    bank = bank.to(device=ref.device, dtype=ref.dtype)
    model.expertbank = bank
    return bank
