"""BlockDiffuse prototype: block-parallel byte refinement on the shipped arm.

One forward covers B positions.  Inside the current block the exact-attention
layers attend bidirectionally (a mask override); the prefix before the block
is the carried KV window, untouched.  A block is committed by masked
refinement: start from a neutral fill, R passes, each pass predicts every
uncommitted position in parallel and commits the most confident ones.  The
grammar FSM can mask invalid bytes at each position at each pass.  KV and the
slow-path state for the block are written once, at commit.

The stepper is organ/kvcache.SlowStepper (the shipped per-byte decode path
that carries this checkpoint's slow path, bank and z), so a pass and a
one-byte call run the same arithmetic and their costs are comparable.

Caveat that is a property of the model, not the prototype: the slow path
(GDN2 delta rule) is a recurrence over positions, so inside a block it stays
causal - only the window/exact attention layers are made bidirectional.  The
refinement passes refresh its state, which is the doc's "staleness" point.

No training.  The arm was never trained with a mask symbol, so the fill id and
the confidence schedule are reported as swept, not assumed.
"""
import copy

import torch
import torch.nn.functional as F

from kvcache import SlowStepper


# ---------------------------------------------------------------- state -----
def snapshot(s):
    """Everything a stepper call mutates.  Tensor contents are never changed
    in place (the code reassigns list items / attributes), so holding the
    references is enough; restore copies the containers."""
    return {
        "t": s.t, "k0": s.k0, "k": list(s.k), "v": list(s.v),
        "bank": getattr(s, "bank", None),
        "mems": list(getattr(s, "mems", None) or []),
        "read_vec": getattr(s, "read_vec", None),
        "tile_sums": (None if getattr(s, "tile_sums", None) is None
                      else list(s.tile_sums)),
        "tile_x": (None if getattr(s, "tile_x", None) is None
                   else list(s.tile_x)),
        "tile_n": getattr(s, "tile_n", 0),
        "ptr_hist": list(getattr(s, "_ptr_hist", [])),
    }


def restore(s, snap):
    s.t, s.k0 = snap["t"], snap["k0"]
    s.k, s.v = list(snap["k"]), list(snap["v"])
    if hasattr(s, "bank"):
        s.bank = snap["bank"]
        s.mems = list(snap["mems"])
        s.read_vec = snap["read_vec"]
        s.tile_sums = (None if snap["tile_sums"] is None
                       else list(snap["tile_sums"]))
        s.tile_x = None if snap["tile_x"] is None else list(snap["tile_x"])
        s.tile_n = snap["tile_n"]
        s._ptr_hist = list(snap["ptr_hist"])


# ------------------------------------------------------------- refinement ---
class BlockRefine(SlowStepper):
    """SlowStepper plus a bidirectional in-block pass and the refine loop."""

    def _block_mask(self, T, K, sinks, bidi, dev):
        """(1,1,T,K) visibility: every carried key (the stepper pre-sliced the
        carry to what a row may see) plus either the causal triangle or the
        whole block."""
        kc = K - sinks - T
        idx = torch.arange(T, device=dev)
        inblk = (torch.ones(T, T, dtype=torch.bool, device=dev) if bidi
                 else idx[None, :] <= idx[:, None])
        return torch.cat([torch.ones(T, sinks + kc, dtype=torch.bool,
                                    device=dev), inblk], dim=1)[None, None]

    class _Mask:
        def __init__(self, stepper, bidi):
            self.s, self.bidi = stepper, bidi

        def __enter__(self):
            self.saved_attn, self.saved_carry = [], []
            for blk in self.s.m.blocks:
                self.saved_attn.append(blk._attn_mask)
                blk._attn_mask = (
                    lambda T, K, dev, b=blk: self.s._block_mask(
                        T, K, b.sinks, self.bidi, dev))
            self.saved_carry = self.s._carry_mask
            self.s._carry_mask = (
                lambda T, sinks, kc, dev: self.s._block_mask(
                    T, sinks + kc + T, sinks, self.bidi, dev))
            return self.s

        def __exit__(self, *exc):
            for blk, f in zip(self.s.m.blocks, self.saved_attn):
                blk._attn_mask = f
            self.s._carry_mask = self.saved_carry
            return False

    def masked(self, bidi):
        """Context manager: the next byte() call uses this in-block mask."""
        return BlockRefine._Mask(self, bidi)

    # ------------------------------------------------------------ grammar --
    @staticmethod
    def grammar_sets(grammar, ids):
        """Per-position (allowed byte set, termination) along ids, from a copy
        of the live FSM state; None after the first dead position."""
        g = copy.copy(grammar)
        g.state = set(grammar.state)
        out = []
        for i in range(ids.shape[1]):
            allowed, term = g.allowed()
            out.append((allowed, term))
            if not g.step(int(ids[0, i])):
                out.extend([None] * (ids.shape[1] - i - 1))
                break
        return out

    # -------------------------------------------------------------- refine --
    def refine(self, B, R, first_input, init_id=0, grammar=None,
               per_pass=None, confidence_threshold=None, repair=False):
        """Commit B bytes with R refinement passes over one B-position call.

        The byte model's row j predicts byte t+j+1, so a block of inputs at
        t..t+B-1 commits the bytes t+1..t+B: row j's prediction is written
        into input j+1 (row B-1's into the next block's first input).  Row 0's
        input is the last committed byte, so it is always known.

        Returns dict(outputs (B,), next_input, passes, forwards, committed,
        logits_hist, commit_pass, per_pass_bytes, repairs).
        """
        if B > self.band_end() - self.t:
            raise ValueError(f"block {B} crosses the band edge at "
                             f"{self.band_end()}")
        if per_pass is None:
            per_pass = max(1, -(-B // R))
        snap = snapshot(self)
        # one extra column holds the next block's first input (row B-1's
        # prediction is the byte at t+B, past this block's inputs)
        guess = torch.full((1, B + 1), init_id, dtype=torch.long,
                           device=self.dev)
        guess[0, 0] = int(first_input)
        committed = torch.zeros(B, dtype=torch.bool)   # output rows
        commit_pass = torch.full((B,), -1, dtype=torch.long)
        passes, logits = 0, None
        per_pass_bytes, logits_hist = [], []
        leak_commits = 0
        while passes < R and not bool(committed.all()):
            restore(self, snap)
            with self.masked(bidi=True):
                logits = self.byte(guess[:, :B])
            passes += 1
            logits_hist.append(logits.clone())
            probs = F.softmax(logits[0].float(), dim=-1)
            sets = (self.grammar_sets(grammar, guess[:, :B])
                    if grammar is not None else [None] * B)
            conf = probs.max(-1).values.clone()
            pick_arg = probs.argmax(-1)
            for i in range(B):
                if sets[i] is None or committed[i]:
                    continue
                allowed, _term = sets[i]
                if allowed:
                    a = torch.tensor(sorted(allowed), device=self.dev,
                                     dtype=torch.long)
                    conf[i] = probs[i, a].max()
                    pick_arg[i] = a[probs[i, a].argmax()]
            cand = torch.where(committed, torch.full_like(conf, -1.0), conf)
            n = min(per_pass, int((~committed).sum()))
            if confidence_threshold is not None:
                n = min(n, int((cand >= confidence_threshold).sum()))
            n = max(n, 1) if not bool(committed.all()) else 0
            order = cand.argsort(descending=True)[:n]
            for i in order.tolist():
                if i + 1 < B and bool(committed[i + 1]):
                    leak_commits += 1   # row i predicts row i+1's input
                self._write(guess, i, pick_arg[i])
                committed[i] = True
                commit_pass[i] = passes - 1
            per_pass_bytes.append(int(n))
        if logits is not None:
            for i in range(B):
                if not committed[i]:
                    self._write(guess, i, logits[0, i].argmax())
                    commit_pass[i] = passes - 1
        # The FSM mask at the frontier is exact; later rows walk the current
        # guesses.  Repair makes the block FSM-valid again by replacing the
        # first committed byte the true FSM path rejects with the best
        # allowed byte, then re-walking from there.
        repairs = 0
        if grammar is not None and repair and logits_hist:
            g = copy.copy(grammar)
            g.state = set(grammar.state)
            last = logits_hist[-1][0]
            for i in range(B):
                allowed, _term = g.allowed()
                b = int(guess[0, i + 1])
                if allowed and b not in allowed:
                    a = torch.tensor(sorted(allowed), device=self.dev,
                                     dtype=torch.long)
                    guess[0, i + 1] = a[last[i, a].argmax()]
                    repairs += 1
                    b = int(guess[0, i + 1])
                if not g.step(b):
                    break
        # commit: one causal advance writes KV / slow state for the block
        restore(self, snap)
        self.byte(guess[:, :B])
        return {"outputs": guess[0, 1:B + 1].clone(),
                "next_input": int(guess[0, B]),
                "bytes": guess[:, :B].clone(), "passes": passes,
                "forwards": passes + 1, "committed": committed,
                "logits": logits, "per_pass_bytes": per_pass_bytes,
                "logits_hist": logits_hist, "commit_pass": commit_pass,
                "repairs": repairs, "leak_commits": leak_commits}

    @staticmethod
    def _write(guess, row, byte):
        """Row `row`'s prediction is the input at row+1."""
        guess[0, row + 1] = byte


# ------------------------------------------------------------------ data ----
def byte_ids(raw):
    buf = bytearray(raw)
    return torch.tensor(buf, dtype=torch.long)[None]


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]
