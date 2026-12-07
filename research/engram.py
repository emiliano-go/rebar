"""Phase 3.1: a hashed n-gram memory for the FREQUENT, with no position in it.

Orders 2, 3 and 4. Each order has 2^18 buckets of 4 learned values. A read sums the three orders'
projections into the model's logits. Nothing in here knows where in the document it is -- that is the
whole distinction from the copy table, and test 3.3 exists to prove it stays that way.
"""
import torch
import torch.nn as nn

ORDERS = (2, 3, 4)
BITS = 18
BUCKETS = 1 << BITS
SLOTS = 4


class Engram(nn.Module):
    def __init__(self, vocab=260):
        super().__init__()
        self.vocab = int(vocab)
        self.tables = nn.ModuleList([nn.Embedding(BUCKETS, SLOTS) for _ in ORDERS])
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.02)
        self.proj = nn.ModuleList([nn.Linear(SLOTS, self.vocab, bias=False) for _ in ORDERS])

    @staticmethod
    def keys(ids, order):
        """Hash of the `order` bytes ending at each position. ids: (B, T) long -> (B, T) long."""
        B, T = ids.shape
        h = torch.zeros((B, T), dtype=torch.long, device=ids.device)
        for j in range(order):
            shift = torch.zeros_like(ids)
            if j < T:
                shift[:, j:] = ids[:, :T - j]
            h = (h * 1000003 + shift.clamp(0, 259)) % BUCKETS
        return h

    def read(self, ids):
        """(B, T, vocab) additive logit contribution."""
        out = 0
        for oi, order in enumerate(ORDERS):
            k = self.keys(ids, order)
            out = out + self.proj[oi](self.tables[oi](k))
        return out

    def forward(self, ids, base_logits):
        return base_logits + self.read(ids)


def digit_mask(gold):
    return (gold >= 48) & (gold <= 57)


def alpha_mask(gold):
    return ((gold >= 97) & (gold <= 122)) | ((gold >= 65) & (gold <= 90))
