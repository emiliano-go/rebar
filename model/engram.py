"""A hashed n-gram prior added to the residual stream, not to the logits.

`research/scripts/engram.py` learns one projection per order straight into the
vocabulary - an additive logit prior. The decoder's `_tile_embed` instead calls

    _eng = getattr(self, "engram", None)
    if _eng is not None:
        x = _eng.apply(x, ids[:, t0:t1])

so the engram this module defines reads the same hashed tables but projects
their concatenation back into the residual width `d` and adds it to `x`, gated
by one scalar. That is the difference the Rust port documents: the additive
form has `proj.<order>.weight` in its state dict, the residual form has a
single `proj.weight`.

The hash is the one `research/scripts/verify_s127.py` pins down: fold the
orders' bytes OLDEST to NEWEST, multiply by 1000003 each step, add a per-order
salt 7919*order at the end. At position t an order-k hash reads ids[t-k+1..t];
positions before the sequence start contribute 0. `_tile_embed` passes one
tile's ids, so the tile's first positions are hashed with a zero prefix exactly
as the reference's zero padding does - the hash is tile-local by construction.

Inertness is a contract, not a convention: an attached but inactive engram
returns x unchanged (the same object), and an active engram whose gate is 0
adds exactly zero. Every existing run therefore stays bit-identical, and a
checkpoint that carries no engram loads into a model that has none.
"""
import torch
import torch.nn as nn

# The reference's fold multiplier and per-order salt.
MULT = 1000003
SALT = 7919


class Engram(nn.Module):
    """Hashtable n-gram memory: one embedding table per order, one projection.

    `tables[o]` is (2**bits, dim); a position's read concatenates the tables'
    rows for its per-order hashes into dim*len(orders) values and `proj` maps
    that back to d. `gate` is a scalar, passed through tanh, so a zero gate is
    exactly no contribution.
    """

    def __init__(self, d, orders=(2, 3, 4), dim=4, bits=18, gate_init=0.0):
        super().__init__()
        if int(d) < 1:
            raise ValueError("engram width d must be positive, got %r" % (d,))
        if int(dim) < 1:
            raise ValueError("engram dim must be positive, got %r" % (dim,))
        if int(bits) < 1:
            raise ValueError("engram bits must be positive, got %r" % (bits,))
        orders = tuple(int(o) for o in orders)
        if not orders or any(o < 1 for o in orders):
            raise ValueError("engram orders must be positive, got %r"
                             % (orders,))
        self.d = int(d)
        self.orders = orders
        self.dim = int(dim)
        self.bits = int(bits)
        self.n_buckets = 1 << self.bits
        self.tables = nn.ModuleList(
            [nn.Embedding(self.n_buckets, self.dim) for _ in self.orders])
        # Bias-free: the state keys of the residual engram are the tables,
        # `proj.weight` and `gate` - a bias would be one more thing a
        # checkpoint could silently fail to carry.
        self.proj = nn.Linear(self.dim * len(self.orders), self.d, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        # A plain attribute, not a buffer: it is configuration, not weights,
        # so it must not appear in the state dict.
        self._active = False

    # ---------------------------------------------------------------- hashing
    def buckets(self, ids, order):
        """(B, T) bucket for the `order` bytes ending at each position.

        Oldest byte first so the fold is the reference's:
        h = h * 1000003 + id[t - offset], and (h + order * 7919) at the end.
        ids[t - offset] for t < offset is 0 (the sequence's zero padding).
        """
        order = int(order)
        if order < 1:
            raise ValueError("order must be positive, got %r" % (order,))
        B, T = ids.shape
        h = torch.zeros((B, T), dtype=torch.long, device=ids.device)
        for offset in reversed(range(order)):
            shifted = torch.zeros_like(ids)
            if offset < T:
                shifted[:, offset:] = ids[:, :T - offset]
            h = (h * MULT + shifted) % self.n_buckets
        return (h + order * SALT) % self.n_buckets

    def hash_ids(self, ids):
        """One (B, T) bucket tensor per order, in `self.orders` order."""
        return [self.buckets(ids, order) for order in self.orders]

    # ---------------------------------------------------------------- forward
    def forward(self, ids):
        """(B, T, d) residual contribution for ids (B, T) long."""
        parts = [table(h) for table, h in zip(self.tables, self.hash_ids(ids))]
        return self.proj(torch.cat(parts, dim=-1))

    def apply(self, x, ids):
        """x + tanh(gate) * read(ids), or x itself while inactive.

        The inactive branch returns the very same tensor: that is what makes
        attaching an engram to an existing model bit-identical.
        """
        if not self._active:
            return x
        return x + torch.tanh(self.gate) * self.forward(ids)

    # ------------------------------------------------------------- activation
    def activate(self):
        self._active = True
        return self

    def deactivate(self):
        self._active = False
        return self

    @property
    def active(self):
        return self._active

    def count(self):
        """Parameter counts by component and in total."""
        tables = sum(p.numel() for p in self.tables.parameters())
        proj = sum(p.numel() for p in self.proj.parameters())
        gate = self.gate.numel()
        return {"tables": tables, "proj": proj, "gate": gate,
                "total": tables + proj + gate}


def build(model, bits=18, orders=(2, 3, 4), dim=4, gate_init=0.0):
    """Attach an inert Engram to `model.engram` and return it.

    Inert on purpose: the caller activates it, so a model that merely builds one
    keeps producing the bytes it produced before.
    """
    eng = Engram(d=model.d, orders=orders, dim=dim, bits=bits,
                 gate_init=gate_init)
    model.engram = eng
    return eng
