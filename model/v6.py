# ruff: noqa: F401  # re-exports carry helpers used by tests
"""REBAR v6, persistent cross-stream index + predictive-coding loss + sleep.

Three changes over v5, each from a measured diagnosis:

1. PERSISTENT CROSS-STREAM INDEX (the far-retrieval fix, from the gate
   diagnostic: the READ content is OOD at 4K because training never
   retrieved from that far back). The index table persists across training
   steps; retrieval events are synthesized at log-uniform[64, 8192]
   distances with >=30% beyond 2048 (Memorizing Transformers 2203.08913's
   recipe: distance-blind reads exercised at far distances).

2. PREDICTIVE-CODING LOSS (from the neuroscience research: 2604.03263
   improves delayed-recall 14.396 -> 12.031 with a k-step-ahead prediction
   head). The bank's readout gets graded on predicting k tiles ahead,
   forcing it to carry information forward.

3. SLEEP LOOP (from Sleep-time Compute 2605.26099: N offline recurrent
   passes converting bank content into delta-rule fast weights, then the
   bank is compressed). The delta-rule levels ARE the persistent fast
   weights; the sleep pass replays bank entries into them.
"""
import math
import os
import sys

import numpy as np
import torch

from carry import (SummaryConv, _pool_groups, compress_carry,
                       copy_candidates, keep_keys, recon_loss,
                       recon_term)  # noqa: E402,F401
import torch.nn as nn
from functools import partial
from torch.utils.checkpoint import checkpoint

_ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eclipse", "src")
if os.path.isdir(_ecl):
    sys.path.insert(0, _ecl)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v5 import Rebar5  # noqa: E402


def _tmean(t, v):
    """Mean over a tile, ignoring padded columns.

    The pooled grafts summarise a whole tile, so a pad column would otherwise
    change the summary and, through the slow read, every later tile. v=None
    reproduces t.mean(dim=1) exactly, which is what every existing run does.
    """
    if v is None:
        return t.mean(dim=1)
    w = v.to(t.dtype).unsqueeze(-1)
    return (t * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

















class PersistentIndex:
    """Cross-stream index: the table persists across training steps.

    Snapshots survive stream boundaries; a training stream's reads hit
    content stored in earlier streams (the far-retrieval regime).
    """

    def __init__(self, table_bits=18, d=128, device="cuda", ways=1):
        self.size = 1 << table_bits
        self.ways = int(ways)
        if self.ways not in (1, 2):
            raise ValueError("ways must be 1 or 2")
        # A 2-way table halves eviction at the same memory: a key evicts another
        # only when BOTH slots of its set are taken by different keys, which is
        # the square of the direct-mapped probability. At 1 MiB and 2^23 slots
        # that is the difference between losing ~4 facts in 32 and ~nil.
        self.sets = self.size // self.ways
        self.d = d
        self.device = device
        self.table = torch.zeros(self.size, d, device=device)
        self.seen = torch.zeros(self.size, 1, device=device)
        # fingerprint of the key that last wrote each slot (-1 = empty);
        # a retrieve only counts if the fingerprint matches, so two
        # 8-grams colliding on the same slot cannot read each other.
        self.fp = torch.full((self.size,), -1, dtype=torch.long, device=device)
        self.age = torch.zeros(self.size, dtype=torch.long, device=device)
        # WHERE, not just what. The table answers "which summary", and a span
        # that can be re-read needs the position too, or the index can hand over
        # a byte and nothing else. -1 = no position recorded.
        self.pos = torch.full((self.size,), -1, dtype=torch.long, device=device)
        self.tick = 0
        self.read_only = False

    def reset(self):
        """Invalidate every slot without rewriting the table.

        retrieve() gates on `seen > 0 & fp == key`, so clearing those two small
        vectors, 2^bits counters and fingerprints, makes every stored value
        unreachable. Clearing the table itself would be 2^bits x d floats of
        memory traffic between samples for no observable difference.
        """
        self.seen.zero_()
        self.fp.fill_(-1)
        self.pos.fill_(-1)
        self.tick = 0

    def clone(self):
        """Deep copy, eval passes a clone so evaluation stores never
        pollute the live index (findings F2/F3 of the adversarial audit)."""
        other = PersistentIndex(table_bits=int(math.log2(self.size)), d=self.d,
                                device=self.device, ways=self.ways)
        other.table = self.table.clone()
        other.seen = self.seen.clone()
        other.fp = self.fp.clone()
        other.age = self.age.clone()
        other.pos = self.pos.clone()
        other.tick = self.tick
        other.read_only = self.read_only
        return other

    def store(self, keys, snapshots, positions=None):
        """keys: (n,) int64; snapshots: (n, d), scatter, latest-wins.

        Duplicate slots WITHIN one call must resolve to the LAST writer for
        all three tensors together: three independent scatters over
        duplicate indices let fp record key K while table holds a different
        same-call writer's snapshot (audit F1, the fingerprint defense
        defeated by call-internal collisions). Dedupe first.
        """
        if self.read_only:
            return
        if self.ways == 2:
            base = (keys % self.sets) * 2
            take0 = (self.fp[base] == keys) | (self.seen[base].squeeze(-1) == 0)
            # Two keys of the SAME set arriving in one call would both see an
            # empty slot 0 and overwrite each other, so at most one key per set
            # may take the first way in a given call; the rest go to way 1.
            order_b = torch.argsort(base, stable=True)
            sb = base[order_b]
            first = torch.ones_like(sb, dtype=torch.bool)
            if sb.numel() > 1:
                first[1:] = sb[1:] != sb[:-1]
            own0 = torch.zeros_like(take0)
            own0[order_b] = first
            # If the key already lives in way 1, update it there; otherwise, when
            # both ways are occupied by other keys, evict the OLDER one rather
            # than always way 1. Under a stream, always taking way 1 throws away
            # the most recently written of the two.
            take1 = self.fp[base + 1] == keys
            empty1 = self.seen[base + 1].squeeze(-1) == 0
            older0 = self.age[base] <= self.age[base + 1]
            idx = torch.where(
                take0 & own0, base,
                torch.where(take1 | empty1, base + 1,
                            torch.where(older0, base, base + 1)))
        else:
            idx = keys % self.size
        order = torch.argsort(idx, stable=True)
        idx_s = idx[order]
        keep = torch.ones_like(idx_s, dtype=torch.bool)
        keep[:-1] = idx_s[:-1] != idx_s[1:]  # last occurrence per slot
        f_idx = idx_s[keep]
        self.table[f_idx] = snapshots[order][keep].detach()
        self.seen[f_idx] = 1.0
        self.fp[f_idx] = keys[order][keep]
        self.age[f_idx] = self.tick
        if positions is not None:
            self.pos[f_idx] = positions[order][keep]
        self.tick += 1

    def retrieve(self, keys):
        """keys: (n,) -> (values (n,d), hit (n,1)).

        hit is 1 only when the slot was written by THIS key (fingerprint
        match); a slot overwritten by a different colliding 8-gram reads as
        empty rather than returning the wrong snapshot.
        """
        idx = self._slot(keys)
        hit = (self.seen[idx].squeeze(-1) > 0) & (self.fp[idx] == keys)
        return self.table[idx], hit.float().unsqueeze(-1)

    def _slot(self, keys):
        if self.ways == 2:
            base = (keys % self.sets) * 2
            hit0 = (self.seen[base].squeeze(-1) > 0) & (self.fp[base] == keys)
            return torch.where(hit0, base, base + 1)
        return keys % self.size

    def retrieve_pos(self, keys):
        """keys: (n,) -> (positions (n,), hit (n,)). Where, not what."""
        idx = self._slot(keys)
        hit = (self.seen[idx].squeeze(-1) > 0) & (self.fp[idx] == keys)
        return self.pos[idx], hit


def sample_far_distances(rng, n, d_min=64, d_max=8192, far_min=2048, far_frac=0.35):
    """A mix that GUARANTEES far_frac of distances land above far_min: the
    far fraction is drawn log-uniform from [far_min, d_max]; the rest from
    [d_min, far_min). This makes >= 30% beyond 2048 structural, not
    an accident of the log-uniform's tails."""
    n_far = max(1, int(n * far_frac))
    n_near = n - n_far
    far = np.exp(rng.uniform(math.log(far_min), math.log(d_max), n_far))
    near = np.exp(rng.uniform(math.log(d_min), math.log(far_min), n_near)) if n_near else np.array([])
    all_d = np.concatenate([far, near])
    rng.shuffle(all_d)
    return all_d.astype(int)


class Rebar6(Rebar5):
    """v5 + persistent index + predictive-coding loss + sleep."""

    def __init__(self, *args, **kw):
        copy_ngram = int(kw.pop("copy_ngram", 0) or 0)
        pointer_head = int(kw.pop("pointer_head", 0) or 0)
        loop = int(kw.pop("loop", 0) or 0)
        super().__init__(*args, **kw)
        self.k_ahead = 4
        self.pc_head = nn.Linear(self.d, self.d, bias=False)
        # Hardwired induction bias (see copy_candidates): off unless asked, and
        # the strength is one learned scalar so training can turn it down where
        # a repeated n-gram is a false friend. Built here, before any load, so
        # a checkpoint carrying it loads by name like every other parameter.
        self.copy_ngram = copy_ngram
        if copy_ngram > 0:
            self.copy_beta = nn.Parameter(torch.tensor(30.0))
        # Learned pointer (pointer-generator style): the decoder state scores
        # source positions by content, and the copy distribution over the byte
        # after each attended position mixes with the vocabulary distribution
        # at a learned per-position gate. Unlike the exact-match bias above,
        # the matching is semantic - the loss on a copied byte flows straight
        # into the scores that selected it.
        self.pointer_head = pointer_head
        if self.pointer_head:
            self.ptr_q = nn.Linear(self.d, self.d, bias=False)
            self.ptr_k = nn.Linear(self.d, self.d, bias=False)
            self.ptr_gate = nn.Linear(self.d, 1)
            # Zero-init gate (w and b): the copy/generate mix starts at 0.5
            # neutral. The old bias-2.0 start raced the q/k alignment on
            # raw hidden states (norms ~25-55, common-mode dominant):
            # the gate saturated shut or open within ~100 steps, before
            # matching could form (diagnosis Round 103). ptr_temp scales
            # the cosine scores (QKNorm-style); trained, not derived.
            nn.init.zeros_(self.ptr_gate.weight)
            nn.init.zeros_(self.ptr_gate.bias)
            self.ptr_temp = nn.Parameter(torch.tensor(8.0))
            # Composed pointer priors (comboA): both zero-init, so an
            # untrained or old checkpoint is bit-identical to the shipped
            # head. ptr_state_kernel is a 5-tap kernel over (source -
            # cursor) for an explicit copy-state cursor; ptr_rel_bias is a
            # log2-distance prior over 8 buckets. ptr_variant selects which
            # are applied ("rel", "state", or both joined by "+").
            self.ptr_state_kernel = nn.Parameter(torch.zeros(5))
            self.ptr_rel_bias = nn.Parameter(torch.zeros(8))
            self.ptr_variant = ""
        # Zero-init residual recurrence. K=1 (and K>1 before training) is the
        # plain stack bit for bit; each later pass can mix in a gated residual
        # plus a learned injection of the original tile input. The projection
        # starts as the identity so the injection gates have a non-zero signal
        # from the first step while still adding nothing until they move.
        self.loop_enabled = bool(loop)
        if self.loop_enabled:
            self.loop_max = 8
            self.loop_gate = nn.Parameter(torch.zeros(self.loop_max, self.d))
            self.loop_inject = nn.Parameter(torch.zeros(self.loop_max, self.d))
            self.loop_proj = nn.Linear(self.d, self.d, bias=False)
            nn.init.eye_(self.loop_proj.weight)

    def pack_keys(self, ids):
        """(B,T) -> (B,T) int64: trailing n-gram key, n = `key_order`.

        The vocab has 260 symbols (raw bytes + EOT etc.), so plain base-256
        folding is non-injective (ids >= 256 alias). Folding (id+1) in base
        261 keeps distinct 8-grams distinct up to int64 wraparound; the
        stored fingerprint then rejects the ~0 remaining collisions.

        `key_order` defaults to 8 and leaves every existing run bit-identical.
        At 16 the key is the 8-gram ending here mixed with the 8-gram ending
        eight bytes earlier, sixteen bytes cannot be folded into an int64,
        because 261**8 already overflows it. This is the fix for the ambiguity
        measured on a 1 MiB document: the trailing eight bytes of ordinary
        phrasing occur everywhere, so an 8-byte key fires on the wrong place
        (`seen` 0.344, positions near the start); sixteen bytes are specific.
        """
        n = int(getattr(self, "key_order", 8))
        if n not in (8, 16):
            raise ValueError("key_order must be 8 or 16, got %r" % (n,))
        B, T = ids.shape
        keys = self._fold8(ids)
        if n == 16:
            prev = torch.zeros_like(ids)
            if T > 8:
                prev[:, 8:] = ids[:, :T - 8]
            keys = self._mix(keys, self._fold8(prev))
        # sentinel for the partial keys at the stream head: a -1 key can never
        # fingerprint-match a stored key, so the aliasing of audit F5 is blocked
        # at the index level itself.
        keys[:, :min(n - 1, T)] = -1
        return keys

    @staticmethod
    def _fold8(ids):
        B, T = ids.shape
        keys = torch.zeros(B, T, dtype=torch.int64, device=ids.device)
        for k in range(8):
            shifted = torch.zeros_like(ids)
            shifted[:, k:] = ids[:, :T - k] if k > 0 else ids
            keys = keys * 261 + (shifted + 1)
        return keys

    @staticmethod
    def _mix(a, b):
        """64-bit avalanche of two 8-gram folds.

        Both constants fit in signed int64 and torch wraps on overflow, which
        the base-261 fold already relies on. Mixing rather than concatenating
        keeps the key a single int64, so the index's slot arithmetic and
        fingerprint comparison are unchanged.
        """
        h = a * 6364136223846793005 + b * 1442695040888963407
        h = h ^ (h >> 33)
        h = h * 3202034522624059733
        h = h ^ (h >> 29)
        return h

    def forward(self, ids, ids_cpu=None, ent=None, persistent_index=None,
                force_byte=None,
                sink=None, state=None, state_out=None, keys=None,
                emb_override=None, pos_off=None, valid=None,
                return_hidden=False):
        """emb_override=(B, T, d) replaces the embedding lookup, so a caller can
        put a continuous vector at a position that stands for a thought rather
        than a byte. ids is still read for positions, keys and the output head.

        sink=(t0, t1, logits_tile) scores a tile and releases it, for
        prefill long enough that retaining every logit would not fit.

        state= continues an earlier call and state_out= captures what the next
        call needs, so a long prefill can be scanned in windows instead of
        held as one tensor. A window is NOT a stream head: its first positions
        have real 8-grams reaching back into the previous window, so the caller
        passes keys= (built from the bytes before the window) and pack_keys is
        not used, otherwise the boundary would be scored with -1 sentinels.
        A window may start anywhere unless a tile-keyed graft is active (`slow`
        or a live index), which is what lets a decode loop carry the KV window
        one byte at a time.

        The body is setup -> per-tile (embed, blocks, join, tail) -> head
        biases, split into one helper per stage (<200 lines each) over a
        shared state dict; the order and every computation are unchanged.

        return_hidden=True appends the final normed hidden states (B, T, d)
        to the return: (logits, bank_reads, hidden). It is the tap a reader
        head needs, and it is refused with sink= because a released tile
        cannot be returned.
        """
        if return_hidden and sink is not None:
            raise ValueError("return_hidden cannot be combined with sink=")
        S = self._forward_setup(ids, ids_cpu, ent, persistent_index, state,
                                keys, valid)
        for ti, (t0, t1) in enumerate(S["tiles"]):
            x = self._tile_embed(S, t0, t1, emb_override, persistent_index)
            x, hs, newkv = self._tile_blocks(S, x, t0, t1, pos_off)
            self._tile_join(S, newkv)
            self._tile_tail(S, x, hs, t0, t1, ti, sink, persistent_index)
        if state_out is not None:
            # Everything the next window needs, detached: the KV window that
            # carries attention across the join, the bank, the slow-path
            # memory matrices and read vector, and the absolute position.
            state_out.update({
                "wbufs": [(None if k is None else k.detach(),
                           None if v is None else v.detach())
                          for k, v in S["wbufs"]],
                "bank": None if S["bank"] is None else S["bank"].detach(),
                "read_vec": S["read_vec"].detach(),
                "mems": None if S["mems"] is None
                        else [m.detach() for m in S["mems"]],
                # fast-weight state, detached like everything else the next
                # window needs
                "mem": None if S["mem"] is None else [
                    (None if m_ is None else (m_[0].detach(), m_[1].detach()))
                    for m_ in S["mem_states"]],
                "tile_idx": S["tile_base"] + len(S["tiles"]),
                "t": S["t_off"] + S["T"],
            })
        if sink is not None:
            # Long prefill scores each tile and drops it, so a multi-mebibyte
            # stream does not hold sequence x vocabulary activations at once.
            return None, S["bank_reads"]
        h = torch.cat(S["outs"], dim=1)
        hn = self.norm(h)
        logits = torch.nn.functional.linear(hn, self.emb.weight)
        logits = self._head_biases(S, h, logits, state, force_byte)
        if return_hidden:
            return logits, S["bank_reads"], hn
        return logits, S["bank_reads"]

    def _forward_setup(self, ids, ids_cpu, ent, persistent_index, state,
                       keys, valid):
        B, T = ids.shape
        dev = ids.device
        # Reset per call. A step may cut its window into several forwards and each
        # produces the reconstruction term for the tiles it ran; accumulating across
        # calls would count an earlier chunk twice, and clearing it in the trainer
        # instead would leave a stale term to be added on the step after the feature
        # was switched off.
        self.recon_parts = []
        # How many positions each of those means covered. A mean over four slots and
        # a mean over four thousand are the same number and not the same evidence,
        # and the column exists to judge whether the compressor moved: without the
        # count, a spike cannot be told from a join that held almost nothing.
        self.recon_sizes = []
        # Padding-aware batch. pos_off[b] is how many pad columns precede row
        # b's real content, and valid[b, j] is whether column j holds a real
        # byte. Both default to None, which leaves every existing run
        # bit-identical: the position stays 1-D, no key mask is built and the
        # tile means are unmasked.
        if valid is not None:
            valid = valid.bool()
        st = state or {}
        t_off = int(st.get("t", 0))
        # Only the tile-keyed grafts need a window to start on a tile boundary:
        # `slow` steps once per tile index, and the index stores one summary per
        # TILE-wide stretch, so both read tile_base as a real tile count. A plain
        # window has no such assumption, and a decode loop that carries the KV
        # window one byte at a time needs to start at an arbitrary position --
        # which is why this guard names the grafts instead of all callers.
        if t_off % self.tile and (self.slow is not None
                                  or (self.use_index
                                      and persistent_index is not None)):
            raise ValueError(
                f"state of a tile-keyed graft must be tile-aligned: "
                f"t={t_off} tile={self.tile}")
        read_vec = st.get("read_vec")
        if read_vec is None:
            read_vec = torch.zeros(B, self.d, device=dev)
        mems = st.get("mems")
        if mems is None and self.slow is not None:
            mems = self.slow.fresh_mems(B, dev, self.emb.weight.dtype)
        if keys is None and self.use_index and persistent_index is not None:
            keys = self.pack_keys(ids)
            if valid is not None:
                # a pad column is not a byte, so it must not be able to match a
                # stored 8-gram; -1 is the sentinel pack_keys already uses for
                # stream-head partial keys.
                keys = keys.masked_fill(~valid, -1)

        g = ({n: self.gates.value(n) for n in self.gates.names}
             if hasattr(self, "gates") else {})
        # torch.zeros, not torch.tensor(0.0): the latter copies a CPU scalar into CUDA,
        # which aborts CUDA graph capture and was the blocker on graph-based decode.
        zero = torch.zeros((), device=dev)
        one = torch.ones((), device=dev)
        bank = st.get("bank")
        bank_reads = []
        wbufs = st.get("wbufs") or [(None, None)] * len(self.blocks)
        # Optional fast-weight state memory, one per block. Carried like the
        # KV window so a long document is summarised rather than attended.
        mem = getattr(self, "mem", None)
        mem_states = (st.get("mem") if st else None) or [None] * len(self.blocks)
        tile_base = t_off // self.tile
        outs = []
        lg_adds = []
        tiles = [(a, min(a + self.tile, T)) for a in range(0, T, self.tile)]
        return {"ids": ids, "B": B, "T": T, "dev": dev, "valid": valid,
                "t_off": t_off, "read_vec": read_vec, "mems": mems,
                "keys": keys, "g": g, "zero": zero, "one": one,
                "bank": bank, "bank_reads": bank_reads, "wbufs": wbufs,
                "mem": mem, "mem_states": mem_states,
                "tile_base": tile_base, "outs": outs, "lg_adds": lg_adds,
                "tiles": tiles}

    def _tile_embed(self, S, t0, t1, emb_override, persistent_index):
        ids, B, dev = S["ids"], S["B"], S["dev"]
        g, one = S["g"], S["one"]
        keys, t_off, lg_adds = S["keys"], S["t_off"], S["lg_adds"]
        read_vec = S["read_vec"]
        x = (self.emb(ids[:, t0:t1]) if emb_override is None
             else emb_override[:, t0:t1])
        # An attached engram is a trainable n-gram PRIOR: it must be added to
        # the input residual once, not per block, and it must be invisible
        # unless something activates it (its gate starts at 0 and `apply`
        # returns x unchanged while inactive), so every existing run stays
        # bit-identical and strict loading keeps working.
        _eng = getattr(self, "engram", None)
        if _eng is not None:
            x = _eng.apply(x, ids[:, t0:t1])
        if self.slow is not None:
            # gated: a graft the model can switch off has to appear in the
            # graph, otherwise its gate is decoration (see probe_gategrad)
            rv = read_vec
            if rv.dim() == 3 and rv.shape[1] != x.shape[1]:
                rv = rv.mean(1, keepdim=True)   # short tail: pool the read
            elif rv.dim() == 2:
                rv = rv[:, None, :]
            x = x + g.get("slow", one) * rv
        if self.use_index and persistent_index is not None:
            h = keys[:, t0:t1].reshape(-1)
            raw, seen = persistent_index.retrieve(h)
            raw = raw.view(B, t1 - t0, -1)
            seen = seen.view(B, t1 - t0, 1)
            if t_off + t0 == 0 and t1 >= 7:
                # stream-head positions 0..6 have partial (zero-padded)
                # keys whose most-significant byte IS the current byte,
                # they alias any stored 8-gram ending in it (audit F5).
                seen[:, :7] = 0.0
            if getattr(self, "index_val", "tile") == "byte":
                lg_adds.append((raw.squeeze(-1).round().long(),
                                seen.squeeze(-1)))
            elif getattr(self, "index_val", "tile") == "logit":
                # Logit-space value. The table holds a distribution over the
                # 260 bytes and it is added to the OUTPUT, because the head
                # is tied to emb.weight and an input-side nudge cannot beat
                # its prior (digit mass 9.07e-3). This is the mechanism the
                # 16-byte copy table uses: it scores 32/32 where the input
                # residual scores 0/32.
                lg_adds.append(raw * seen)
            else:
                gate = torch.sigmoid(self.idx_gate(raw))
                g_idx = g.get("index", torch.ones((), device=dev))
                idx_add = g_idx * torch.tanh(self.idx_proj(raw)) * gate * seen
                x = x + idx_add
        return x

    def _tile_blocks(self, S, x, t0, t1, pos_off):
        ids, B, dev = S["ids"], S["B"], S["dev"]
        valid, t_off = S["valid"], S["t_off"]
        bank, wbufs, g, zero = S["bank"], S["wbufs"], S["g"], S["zero"]
        mem, mem_states = S["mem"], S["mem_states"]
        vt = None if valid is None else valid[:, t0:t1]
        pos = torch.arange(t0, t1, device=dev) + t_off
        if pos_off is not None:
            # (B, T): row b's column j is absolute position j - pad_b, so a
            # padded row sees the rotations it would have seen alone.
            pos = pos[None, :] - pos_off[:, None]
        # n_passes > 1 is inference-time "thinking": the same block stack is
        # applied again to the same hidden state with the same window KV, so
        # each byte costs more serial compute and no parameter is added.
        # Default 1 leaves every existing run bit-identical.
        npass = int(getattr(self, "n_passes", 1))
        if npass < 1:
            raise ValueError(
                f"n_passes={npass} must be >= 1: a pass count of zero would "
                f"run no block stack at all")
        # Depth sharing (method 2) + reuse (method 4), measured together in
        # spike_weights/arms: one block applied 8 times gave 7x fewer parameters for
        # +4.7% bits-per-byte, while a shared low-rank basis (method 3) cost +23% at
        # this scale and is deliberately NOT used.
        #
        #   depth_blocks = k   use only the first k distinct blocks
        #   n_passes     = m   apply that stack m times (already existed)
        #
        # k == len(blocks) and m == 1 reproduces the original model bit for bit, so
        # every existing checkpoint keeps its exact behaviour.
        #
        # --- depth sharing at 250M: measured sweep -----------------------
        # spike_weights/bench_loop.py, d=1280, L=12, 400 steps, identical batches, every
        # arm doing 12 block-applications per token so FLOPs are equal:
        #
        #   12 blk x 1 pass    236.3M params   BPB 8.661   (reference)
        #    6 blk x 2 passes  118.3M params   BPB 8.921   (+3.0%)
        #    4 blk x 3 passes   79.0M params   BPB 8.560   (-1.2%)
        #    2 blk x 6 passes   39.7M params   BPB 6.574   (-24.1%)
        #
        # Two things are established: 6 passes trains STABLY at this size (the risk that
        # mattered), and 2 blocks is 6.0x smaller. What is NOT established is the cost at
        # CONVERGENCE: every arm here is undertrained (BPB 6.6-8.9 where converged is
        # ~2-3), and in the early steep part of the curve fewer parameters fit faster.
        # The literature (ALBERT-style tying) reports a small convergence cost; this sweep
        # neither confirms nor refutes it. Settle it by training each arm to a fixed BPB
        # target and comparing compute, not by comparing 400-step points.
        # --- ternary weights: measured, NOT adopted ---------------------------------
        # Ternary {-1, 0, 1} weights (BitNet b1.58 style, absmean scaling) were tested
        # on the same bench at 260 steps: reference 1.61M params / 3.264 BPB;
        # tied+looped 230K / 3.418; tied+looped+ternary 230K / 4.278. Ternary buys NO
        # parameter reduction (the count is identical), only storage: 1.58 bits per
        # weight instead of 32, so a 230K model packs into ~45 KB instead of ~920 KB.
        #
        # It is not adopted because 260 steps is far too short for a straight-through
        # estimator to converge, so that +31% is a pessimistic bound rather than a
        # verdict. It becomes worth revisiting when all of these hold:
        #   1. a frozen checkpoint is being shipped (ternary is a delivery format, not
        #      a training win: it does not make training faster or smaller);
        #   2. a full-budget run shows BPB within ~10% of the fp32 model at
        #      convergence, not at 260 steps;
        #   3. the exact-retrieval result survives, verify_s148 must still read 1.000,
        #      which is the property most likely to break first under 1.58 bits;
        #   4. the target device is storage- or bandwidth-bound (phone, browser, edge),
        #      since on a normal desktop 920 KB and 45 KB are both negligible.
        nblk = int(getattr(self, "depth_blocks", len(self.blocks)))
        if not 1 <= nblk <= len(self.blocks):
            raise ValueError(f"depth_blocks={nblk} must be in [1, {len(self.blocks)}]")

        def _run_block(li, blk, x_in):
            x = x_in
            m = None
            if valid is not None:
                # keys are [sinks][carried][in-tile]; sinks and carried
                # keys are real bytes of this stream, only in-tile pad
                # columns are excluded. Sinks stay visible so a pad
                # query row never softmaxes over an all-False row.
                kc = 0 if wbufs[li][0] is None else wbufs[li][0].shape[2]
                ns = blk.sinks
                base = blk._attn_mask(t1 - t0, ns + kc + (t1 - t0), dev)
                keep = torch.cat(
                    [torch.ones(B, ns + kc, dtype=torch.bool,
                                device=dev), vt], dim=1)
                if base.dim() == 2:
                    # the v2 builder indexes (T, K)
                    base = base[None, None]
                m = base & keep[:, None, None, :]
            call = partial(blk, bank=bank, pool=self.pool, layer=li,
                           g_bank=g.get("bank", zero),
                           g_moe=g.get("moe", zero), mask=m)
            if self.grad_ckpt and self.training:
                # recompute the block on the way back; the same weights
                # and the same numbers, without keeping every layer's
                # sequence-wide intermediates alive at once
                x, k, v = checkpoint(call, x, pos, wbufs[li][0],
                                     wbufs[li][1], use_reentrant=False)
            else:
                x, k, v = call(x, pos, wbufs[li][0], wbufs[li][1])
            eb = getattr(self, "expertbank", None)
            if eb is not None:
                # Inert by default: with no active slot this returns x
                # unchanged, so a model carrying a bank is bit-identical
                # to one that does not.
                x = eb.apply(x, li)
            if mem is not None:
                x, mem_states[li] = mem[li].apply(x, mem_states[li], ids=ids)
            return x, k, v

        def _run_stack(x_in):
            hs, newkv = [], []
            x = x_in
            for li, blk in enumerate(self.blocks[:nblk]):
                x, k, v = _run_block(li, blk, x)
                hs.append(x)
                newkv.append((k, v))
            return x, hs, newkv

        # Inference-time thinking (think_mode/think_steps/think_anchor):
        # spend K serial sub-steps refining the same endpoint instead of
        # one pass. "off" (default) and K=1 are bit-identical to the plain
        # stack, so every existing checkpoint keeps its behaviour.
        # "damped" sub-steps the whole stack (block-mode), "damped_layer"
        # sub-steps each block in [think_lo, think_hi] (layer-mode; safer
        # for MoE routing, Chen et al. arXiv:2605.23872). Damped Euler:
        # x <- x + (g(x)-x)/K per sub-step, then optionally anchor-blend
        # beta*g(x0) + (1-beta)*x_K (their Alg.3, eq.16). Naive reapplication
        # (advance to t=K) is n_passes above and is kept for comparison.
        tmode = str(getattr(self, "think_mode", "off") or "off")
        if tmode == "off" or tmode == "naive":
            for _pass in range(npass if tmode == "naive" else 1):
                x, hs, newkv = _run_stack(x)
            return x, hs, newkv
        if tmode == "loop":
            K = int(getattr(self, "think_steps", 1))
            if K < 1:
                raise ValueError(f"think_steps={K} must be >= 1")
            if K == 1:
                return _run_stack(x)
            return self._run_loops(_run_stack, x, K)
        if tmode not in ("damped", "damped_layer"):
            raise ValueError(
                f"think_mode={tmode!r} must be off|naive|loop|damped|damped_layer")
        K = int(getattr(self, "think_steps", 1))
        beta = float(getattr(self, "think_anchor", 0.0))
        if K < 1 or not 0.0 <= beta <= 1.0:
            raise ValueError(f"think_steps={K} think_anchor={beta} must be K>=1, 0<=beta<=1")
        if K == 1:
            return _run_stack(x)
        if tmode == "damped":
            anchor = None
            anchor_hs = anchor_kv = None
            for step in range(K):
                y, hs, newkv = _run_stack(x)
                if anchor is None:
                    anchor, anchor_hs, anchor_kv = y, hs, newkv
                x = x + (y - x) / K
            if beta:
                x = beta * anchor + (1.0 - beta) * x
            if beta == 1.0:
                # endpoint and its KV/hs both from the single plain pass
                return anchor, anchor_hs, anchor_kv
            return x, hs, newkv
        lo = int(getattr(self, "think_lo", nblk // 4))
        hi = int(getattr(self, "think_hi", lo + max(1, nblk // 2) - 1))
        if not (0 <= lo <= hi < nblk):
            raise ValueError(f"think window [{lo},{hi}] outside [0,{nblk})")
        hs, newkv = [], []
        for li, blk in enumerate(self.blocks[:nblk]):
            if not lo <= li <= hi:
                x, k, v = _run_block(li, blk, x)
            else:
                anchor = None
                kv0 = None
                for step in range(K):
                    y, k, v = _run_block(li, blk, x)
                    if anchor is None:
                        anchor, kv0 = y, (k, v)
                    x = x + (y - x) / K
                if beta:
                    x = beta * anchor + (1.0 - beta) * x
                if beta == 1.0:
                    k, v = kv0
            hs.append(x)
            newkv.append((k, v))
        return x, hs, newkv

    def _run_loops(self, run_stack, x, K):
        """Fixed-K residual recurrence with per-loop input injection.

        The first pass is the plain stack. Each later pass reads a normalised
        state (the stack was trained on embedding-scale input; its own residual
        output overflows the next pass), then blends a gated residual and a
        gated projection of the original tile input. K=1 never reaches here.
        """
        if not getattr(self, "loop_enabled", False):
            raise ValueError(
                "think_mode='loop' needs a model built with loop=True")
        if K - 1 > self.loop_max:
            raise ValueError(
                f"think_steps={K} needs {K - 1} loop gates, model has "
                f"{self.loop_max}")
        x0 = x
        injected = self.loop_proj(x0)
        x, hs, newkv = run_stack(x0)
        # Keep the side state from the plain pass: the extra passes refine the
        # residual stream for this tile's logits, but the KV/slow-path carry
        # stays the one the untrained plain stack produced. Carrying the
        # normalised extra pass's KV made K>1 lose the baseline behaviour even
        # at zero gates and drove the training CE to ~17.
        base_hs, base_newkv = hs, newkv
        for step in range(1, K):
            y, hs, newkv = run_stack(self.norm(x))
            gate = self.loop_gate[step - 1].view(1, 1, -1)
            inject = self.loop_inject[step - 1].view(1, 1, -1)
            x = x + gate * (y - x) + inject * injected
        return x, base_hs, base_newkv

    def _tile_join(self, S, newkv):
        wbufs = S["wbufs"]
        for li, (k, v) in enumerate(newkv):
            wk_buf, wv_buf = wbufs[li]
            wk = torch.cat([wk_buf, k], dim=2) if wk_buf is not None else k
            wv = torch.cat([wv_buf, v], dim=2) if wv_buf is not None else v
            # win_kv is how many keys survive the tile join. 128 is the
            # long-standing value and stays the default, so a model that
            # never sets it is bit-identical to every run before xctx
            # grew --win_kv (audit of the 1,280-byte wall, report §65).
            # `sink_tiles` keeps that many of the *first* keys verbatim
            # beside the recent ones; 0 is the old truncation exactly.
            wlim = int(getattr(self, "win_kv", 128))
            conv = getattr(self, "summary_conv", None)
            slots = int(getattr(self, "summary_tiles", 0) or 0)
            rate = int(getattr(self, "summary_rate", 2) or 2)
            if conv is not None and hasattr(conv, "convs"):
                # The trainer randomised the deployed ratio for this step;
                # the join and the reconstruction copy below must use the
                # same conv, so the selection is stated on the module once.
                conv.rate = rate
            want_recon = bool(conv is not None and slots > 0
                              and float(getattr(self, "recon_weight", 0.0)))
            held = [] if want_recon else None
            if conv is not None and conv.conv.in_channels != wk.shape[-1]:
                # The carry's last axis is the per-head width, not the model
                # width. A conv built from the wrong one fails inside a
                # convolution on the first step, which says nothing about which
                # number was wrong; say it here instead.
                raise ValueError(
                    "summary_conv is built for %d channels and the join carries "
                    "%d: build it from the per-head width (d // heads)"
                    % (conv.conv.in_channels, wk.shape[-1]))
            wk, wv = compress_carry(wk, wv, wlim,
                                    getattr(self, "sink_tiles", 0),
                                    slots, rate, conv, evicted=held)
            if held:
                body_k, body_v = held[0]
                # A second application of the same module, on a detached copy.
                # The carry's own summaries stay differentiable through the trunk,
                # because that is how the model learns what to write; this copy
                # must not be, because a compression loss reaching the main
                # network prevents learning (Compressive Transformer, item 26d).
                # One module, two graph boundaries.
                self.recon_parts.append(recon_loss(
                    body_k, body_v, conv(body_k.detach()),
                    conv(body_v.detach())))
                self.recon_sizes.append(
                    int(body_k.shape[0] * body_k.shape[2]))
            if getattr(self, "detach_carry", False):
                # A carry that is re-concatenated on every tile is *retained* on
                # every tile, because the join is part of each tile's graph. At
                # win_kv 8192 with 128 tiles that is 4.3 GB holding the same
                # bytes 128 times over. Cutting the graph at the join bounds it
                # to one tile's worth; the carry is still differentiable inside
                # a tile, so the model still learns what to write and read there.
                wk, wv = wk.detach(), wv.detach()
            wbufs[li] = (wk, wv)

    def _tile_tail(self, S, x, hs, t0, t1, ti, sink, persistent_index):
        ids, B, T, dev = S["ids"], S["B"], S["T"], S["dev"]
        valid, g, one = S["valid"], S["g"], S["one"]
        keys, t_off = S["keys"], S["t_off"]
        bank, bank_reads, outs = S["bank"], S["bank_reads"], S["outs"]
        read_vec, mems, tile_base = S["read_vec"], S["mems"], S["tile_base"]
        vt = None if valid is None else valid[:, t0:t1]
        if sink is None:
            outs.append(x)
        else:
            sink(t0, t1, torch.nn.functional.linear(self.norm(x), self.emb.weight))
        need_z = (self.slow is not None or self.pool is not None
                  or self.zp_w is not None or self.use_index
                  or self.has_bank)
        if need_z:
            if self.zp_w is not None:
                # z = (1-g) * last layer + g * the learned cross-layer
                # mixture, so gate 1 reproduces the ungated path exactly
                # and gate 0 reduces the read to the final layer alone.
                # only the blocks that actually ran contribute; with depth_blocks
                # == len(blocks) this is exactly the original softmax
                sel = self.zp_w[:len(hs)]
                w = torch.softmax(sel, dim=0)
                z_mix = sum(w[l_] * _tmean(hs[l_], vt) for l_ in range(len(hs)))
                z_last = (_tmean(hs[-1], vt) if hs else _tmean(x, vt))
                g_zp = g.get("zp", one)
                z = (1.0 - g_zp) * z_last + g_zp * z_mix
            else:
                z = _tmean(x, vt)
            z = torch.tanh(z)
        else:
            z = None
        if z is not None:
            bank = z[:, None, :] if bank is None else torch.cat(
                [bank, z[:, None, :]], dim=1)
            bank_reads.append(z)
        if self.slow is not None:
            read_vec = self.slow.step(
                z, mems, tile_base + ti,
                zrows=x if getattr(self.slow, "rows", False) else None)
        if self.use_index and persistent_index is not None and z is not None and t1 - t0 >= 8:
            # The index keys on the following 8-gram and stores one summary
            # per reference tile, so a block wider than TILE has to build
            # one summary per TILE-wide stretch. Broadcasting the block
            # summary over every key would let a single vector stand for 8
            # or 64 different passages, which is a different index, not a
            # faster one. At TILE the branch below reproduces the old path
            # exactly, including its admission rule: a reference tile stores
            # positions 7..TILE-1 and skips its first seven, because those
            # seven are the ones whose leading context sits in the previous
            # tile.
            local = torch.arange(t1 - t0, device=dev)
            # a position whose trailing key_order-1 bytes are not in the
            # stream has a sentinel key, so it must not be stored
            keep = (local % self.tile) >= (int(getattr(self, "key_order", 8)) - 1)
            mode = getattr(self, "index_val", "tile")
            if mode in ("next", "logit", "byte"):
                # Position-local value: the byte that FOLLOWED the key, as
                # its embedding. The key is local (a trailing 8-gram) and
                # the tile mean is not, so "what came after these eight
                # bytes" was being answered with "what this kilobyte was
                # like on average", a mismatch no table size can fix
                # (report §117: seen=1.0 at 1,048,665 bytes and rank 26).
                # Skipping the last position of the sequence is required
                # because its next byte does not exist.
                # A position-local value is admitted wherever its key is
                # real. `keep` above is the rule for TILE-SUMMARY values: it
                # skips the first 15 of every 64-block because those
                # summaries reach into the previous block. Applying it here
                # dropped 15 of every 64 positions, 76.6 % stored, which
                # is exactly the 22 % of facts that never reached the index
                # and the reason `seen` saturated at 0.781.
                sel = torch.arange(t1 - t0, device=dev)
                sel = sel[(t0 + sel + 1) < T]
                _ksel = keys[:, t0 + sel]                 # (B, n)
                _valid = _ksel != -1                     # per row, not row 0's
                if _valid.any():
                    _rows, _cols = torch.nonzero(_valid, as_tuple=True)
                    wk = _ksel[_valid]
                    nxt = ids[:, t0 + sel + 1][_valid]
                    if mode == "byte":
                        # one number per slot instead of 260: the id of the
                        # byte that followed the key. Read back as a bonus
                        # on that byte's logit, which is the same effect as
                        # the 260-wide distribution at 1/260 of the memory,
                        # so a table big enough to survive collisions fits.
                        vals = nxt.to(torch.float32).unsqueeze(-1)
                    elif mode == "logit":
                        # a distribution over the vocabulary, not a vector
                        # in residual space: 260 wide, added to the logits
                        vals = torch.nn.functional.one_hot(
                            nxt, num_classes=self.emb.weight.shape[0]
                        ).to(torch.float32)
                    else:
                        vals = self.emb(nxt).detach()
                    # positions repeat per batch row to match the
                    # row-major reshape of wk (B, n) -> (B*n,)
                    persistent_index.store(
                        wk.reshape(-1), vals.reshape(-1, vals.shape[-1]),
                        positions=(t_off + t0 + sel)[_cols])
            elif (t1 - t0) % self.tile == 0 and hs:
                nsub = (t1 - t0) // self.tile
                sub = [hh.view(B, nsub, self.tile, self.d).mean(dim=2)
                       for hh in hs]
                if self.zp_w is not None:
                    w = torch.softmax(self.zp_w, dim=0)
                    z_sub = sum(w[l_] * sub[l_] for l_ in range(len(sub)))
                else:
                    z_sub = sub[-1]
                zs = torch.tanh(z_sub)[:, (local // self.tile)[keep]].reshape(
                    -1, self.d)
            else:
                nsel = int(keep.sum())
                zs = z.detach().unsqueeze(1).expand(B, nsel, self.d).reshape(-1, self.d)
            if mode == "tile":
                wk_all = keys[:, t0:t1][:, keep]          # (B, nk)
                _vmask = wk_all != -1
                _pos_all = (t_off + t0
                            + keep.nonzero(as_tuple=True)[0])  # (nk,)
                persistent_index.store(
                    wk_all[_vmask],
                    zs.reshape(B, -1, self.d)[_vmask],
                    positions=_pos_all.unsqueeze(0).expand(B, -1)[_vmask])

        S["bank"], S["read_vec"] = bank, read_vec

    def _head_biases(self, S, h, logits, state, force_byte):
        ids, lg_adds = S["ids"], S["lg_adds"]
        if int(getattr(self, "copy_ngram", 0) or 0) > 0 and ids.shape[1] > 1:
            # The byte after the last previous occurrence of this n-gram gets
            # the learned bonus. Only the full-sequence path reaches here; the
            # tile-sink and chunked paths keep their own ceilings, which the
            # flag's help states rather than hiding.
            beta = torch.relu(self.copy_beta)
            cand = copy_candidates(ids, self.copy_ngram)
            hit = (cand >= 0).to(logits.dtype)
            bonus = torch.zeros_like(logits)
            bonus.scatter_(2, cand.clamp(min=0).unsqueeze(-1),
                           hit.unsqueeze(-1))
            logits = logits + beta * bonus
        if int(getattr(self, "pointer_head", 0) or 0):
            # Learned pointer over source positions (see __init__). Keys are
            # the trunk's own hidden states at source positions, accumulated
            # across chunk calls in `state` (detached, like the carry): a
            # chunked trainer feeding 512-byte pieces still lets a later chunk
            # point back into an earlier one, which is where the answer was.
            # A stateless call (eval, repfill) resets the history, because its
            # ids already carry the whole past. _ptr_hist lives on the module:
            # concurrent forwards on one model would interleave histories, so
            # callers must serialize (the trainer and decoder lock do).
            B, T = ids.shape
            if state is not None:
                if not state.get("_ptr_started"):
                    state["_ptr_hist"] = []
                    state["_ptr_started"] = True
                hist = state.get("_ptr_hist", []) or []
            else:
                # A stateless call (eval, repfill) has no past to continue:
                # its ids already carry the whole sequence. Reusing the
                # module's history here made two identical calls differ and
                # grow the history without bound.
                hist = []
            # Frozen-trunk phases set _ptr_detach_h: detach before the norm
            # so the trunk's activation graph is freed at forward exit
            # (chunk=0 at long seq stays light) while ptr_* still train.
            if getattr(self, "_ptr_detach_h", False):
                h = h.detach()
            # RMSNorm first (the audit's counterfactual): raw warm-trunk h
            # has a dominant common mode (||E[h]|| ~22 of ||h|| ~24) that
            # saturates the softmax into a content-free hub (entropy
            # collapse); normed h + cosine scores keep gradients alive.
            hn = self.norm(h)
            q = torch.nn.functional.normalize(self.ptr_q(hn), dim=-1)
            k_cur = torch.nn.functional.normalize(self.ptr_k(hn), dim=-1)
            keys = torch.cat([hk for hk, _hi in hist] + [k_cur], dim=1) \
                if hist else k_cur
            past_ids = torch.cat([hi for _hk, hi in hist] + [ids], dim=1) \
                if hist else ids
            off = past_ids.shape[1] - T
            cand = torch.zeros_like(past_ids)
            cand[:, :-1] = past_ids[:, 1:]
            copy_dist = torch.zeros_like(logits)
            # Blocked over query positions: the full (T x S) score tensor at
            # seq 8192 is 256MB per copy and OOM'd a weak GPU alongside the
            # eval follower (11/12/26). Row-wise softmax/scatter are exact
            # per row, so blocking changes nothing but peak memory.
            _spos = torch.arange(keys.shape[1], device=ids.device)
            # Composed-pointer inputs for this call. ptr_key_mask (B, S)
            # limits which source keys may be attended (prompt bytes only);
            # _ptr_state carries the inference cursor; ptr_aux_full carries
            # the teacher-forced source in training; _ptr_capture collects
            # the last query row for a decoder. All unset in the baseline.
            _cap = getattr(self, "_ptr_capture", None)
            _kmask = getattr(self, "ptr_key_mask", None)
            if _kmask is not None:
                _kmask = _kmask.bool()
                if _kmask.dim() == 1:
                    _kmask = _kmask.view(1, -1).expand(B, -1)
            _st = getattr(self, "_ptr_state", None)
            _v = getattr(self, "ptr_variant", "") or ""
            _src = getattr(self, "ptr_aux_full", None)
            if _src is not None and (
                    not torch.is_tensor(_src) or _src.dim() != 2
                    or _src.shape[0] != B or _src.device != ids.device):
                _src = None
            _g0 = int(S["t_off"])
            _gk0 = _g0 - (keys.shape[1] - T)

            def _ptr_block(qb, keys_, _qs, _qe):
                _scores = self.ptr_temp * torch.matmul(
                    qb, keys_.transpose(1, 2))
                _tpos = off + torch.arange(_qs, _qe, device=ids.device)
                _allowed = _spos.view(1, 1, -1) < _tpos.view(1, -1, 1)
                if "rel" in _v:
                    # Distant-match prior: bucket the query/source gap by
                    # log2 and add a per-bucket bias. Zero bias is a no-op.
                    _dist = (_tpos.view(-1, 1)
                             - _spos.view(1, -1)).clamp(min=1)
                    _b = torch.clamp(
                        _dist.float().log2().long(), 0,
                        self.ptr_rel_bias.numel() - 1)
                    _scores = _scores + self.ptr_rel_bias[_b].unsqueeze(0)
                if "state" in _v:
                    # Copy-state cursor: the next expected source is the
                    # previous byte's source + 1 (teacher-forced from
                    # ptr_aux_full in training, the decoder's own cursor at
                    # inference). The 5-tap kernel biases the +/-2 window.
                    _gq = (_g0 + _qs) + torch.arange(
                        _qe - _qs, device=ids.device)
                    _cur = _st.get("cursor") if isinstance(_st, dict) else None
                    _prev = None
                    if _cur is not None:
                        _prev = torch.full((B, _qe - _qs), int(_cur),
                                           dtype=torch.long,
                                           device=ids.device)
                    elif _src is not None:
                        _ps = torch.full((B, _qe - _qs), -1,
                                         dtype=torch.long, device=ids.device)
                        _in1 = _gq >= 1
                        if bool(_in1.any()):
                            _ps[:, _in1] = _src[:, (_gq - 1)[_in1]]
                        _prev = torch.where(
                            _ps >= 0, _ps + 1 - _gk0,
                            torch.full_like(_ps, -1))
                    if _prev is not None:
                        _rel = _spos.view(1, 1, -1) - _prev.unsqueeze(-1)
                        _ok = ((_prev.unsqueeze(-1) >= 0) & (_rel >= -2)
                               & (_rel <= 2))
                        _kb = self.ptr_state_kernel[(_rel + 2).clamp(0, 4)]
                        _scores = _scores + torch.where(
                            _ok, _kb, torch.zeros_like(_kb))
                if _kmask is not None:
                    _allowed = _allowed & _kmask[:, None, :]
                _scores = _scores.masked_fill(~_allowed, float("-inf"))
                _attn = torch.softmax(_scores, dim=-1)
                _attn = torch.where(_allowed, _attn,
                                    torch.zeros_like(_attn))
                if _cap is not None and _qe == T:
                    _cap["attn"] = _attn[:, -1].detach()
                # fp32 accumulator, always: under autocast the matmul above
                # is bf16 but softmax promotes to fp32, and scatter_add_
                # refuses a source dtype that differs from the destination.
                # The pointer head is a small fp32 head by design (the Rust
                # pointer weights are kept f32 under REBAR_RS_F16 too), so
                # the cast is the contract rather than a workaround.
                out = torch.zeros(B, _qe - _qs, logits.shape[2],
                                  device=logits.device, dtype=torch.float32)
                out.scatter_add_(
                    2, cand.unsqueeze(1).expand(B, _qe - _qs, -1).clamp(min=0),
                    _attn.float())
                # Auxiliary pointer supervision (--ptr-aux-weight): when the
                # trainer has set ptr_aux_full (global source position per
                # query position, -1 = unsupervised), the CE of the pointer
                # distribution at the true source joins the loss directly.
                # Without it the pointer learns only through the diluted
                # mixture gradient. Key index j sits at global position
                # key0 + j, key0 = this call's t_off minus the carried past.
                aux = torch.zeros((), device=qb.device, dtype=torch.float32)
                cnt = torch.zeros((), device=qb.device, dtype=torch.float32)
                # Pointer probability at the true source, per query (0 off).
                _pv = torch.zeros(B, _qe - _qs, device=qb.device,
                                  dtype=qb.dtype)
                src = getattr(self, "ptr_aux_full", None)
                if src is not None and (
                        not torch.is_tensor(src) or src.dim() != 2
                        or src.shape[0] != B or src.device != qb.device):
                    src = None
                if src is not None:
                    _t0 = int(S["t_off"])
                    _key0 = _t0 - (keys_.shape[1] - T)
                    _gq = (_t0 + _qs) + torch.arange(
                        _qe - _qs, device=qb.device)
                    _tg = torch.full((B, _qe - _qs), -1,
                                     dtype=torch.long, device=qb.device)
                    _in = (_gq >= 0) & (_gq < src.shape[1])
                    if bool(_in.any()):
                        _tg[:, _in] = src[:, _gq[_in]]
                    _ki = _tg - _key0
                    _valid = ((_tg >= 0) & (_ki >= 0)
                              & (_ki < keys_.shape[1]))
                    if bool(_valid.any()):
                        _p = _attn.gather(
                            2, _ki.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                        aux = -torch.log(_p[_valid] + 1e-9).sum()
                        cnt = _valid.float().sum()
                        _pv[_valid] = _p[_valid]
                return out, aux, cnt, _pv

            _aux_parts = []
            _gate_parts = []
            for _qs in range(0, T, 1024):
                _qe = min(T, _qs + 1024)
                if getattr(self, "grad_ckpt", False) and self.training \
                        and torch.is_grad_enabled():
                    # Checkpointed: autograd would otherwise retain every
                    # block's (block x S) scores/attn/index tensors - at
                    # seq17408 that is ~5GB before the trunk's own graph,
                    # which OOM'd chunk=0 joint training at 16k (11/12/26)
                    # even with the blocks checkpointed. Recompute per
                    # block in the backward; only the (block x vocab)
                    # outputs are retained. Inference never pays this.
                    _blk, _aux, _cnt, _pv = checkpoint(
                        _ptr_block, q[:, _qs:_qe], keys, _qs, _qe,
                        use_reentrant=False)
                else:
                    _blk, _aux, _cnt, _pv = _ptr_block(
                        q[:, _qs:_qe], keys, _qs, _qe)
                copy_dist[:, _qs:_qe] = copy_dist[:, _qs:_qe] + _blk
                _aux_parts.append((_aux, _cnt))
                _gate_parts.append((_qs, _qe, _pv.detach()))
            if _aux_parts:
                self._ptr_aux_sum = sum(p[0] for p in _aux_parts)
                self._ptr_aux_cnt = sum(p[1] for p in _aux_parts)
            g = torch.sigmoid(self.ptr_gate(hn))
            if _cap is not None:
                _cap["gate"] = g[:, -1].detach()
                _cap["copy_dist"] = copy_dist[:, -1].detach()
            # Gate penalty at supervised copy positions: lower g in
            # proportion to how well the pointer matched the true source.
            # _pv is detached, so this trains ptr_gate only, never q/k.
            if _gate_parts and self._ptr_aux_cnt is not None:
                _gw = torch.zeros(B, T, device=ids.device, dtype=g.dtype)
                for _qs, _qe, _pv in _gate_parts:
                    _gw[:, _qs:_qe] = _pv
                self._ptr_aux_sum = self._ptr_aux_sum + 2.0 * (
                    g.squeeze(-1) * _gw).sum()
            p = g * torch.softmax(logits, dim=-1) + (1.0 - g) * copy_dist
            # copy_dist rows sum to 1 only where a past exists; at stream
            # position 0 the mixture would leak (1-g) of its mass to
            # nothing (measured 0.5 at the zero-init gate). Renormalize:
            # no past means the trunk's distribution, unscaled.
            p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            logits = torch.log(p + 1e-9)
            new_hist = hist + [(k_cur.detach(), ids.detach())]
            self._ptr_hist = new_hist
            if state is not None:
                state["_ptr_hist"] = new_hist
        # Host-side copy table hands the model a byte to favour. One scatter, no host round-trip
        # beyond a (B,) index, which is what makes batched decode fast.
        if force_byte is not None:
            # Only the LAST position is decoded, so bias only that row. Scattering across the
            # whole (B,T,V) tensor allocates and copies 136 MB per step and cost more than the
            # forward itself (measured 72 ms/step against 16 ms).
            fb = force_byte.to(logits.device).long()
            mask = (fb >= 0).to(logits.dtype)
            add = torch.full_like(fb, 60).to(logits.dtype) * mask
            last = logits[:, -1, :].scatter_add(1, fb.clamp(min=0)[:, None], add[:, None])
            logits = torch.cat([logits[:, :-1, :], last[:, None, :]], dim=1)
        # Copy head: the read already contains the answer (probe 1.000 vs 0.010 chance);
        # this lets it reach the logits directly instead of through the trunk's decoder.
        _cm = getattr(self, "mem", None)
        if _cm is not None:
            _cb = getattr(_cm[-1], "last_bias", None)
            if _cb is not None:
                _b = _cb.to(logits.device)
                _add = (torch.full_like(_b, int(getattr(_cm[-1], "strength", 12.0)))
                        .to(logits.dtype))
                _mask = (_b >= 0).to(logits.dtype)
                logits = logits.scatter_add(
                    2, _b.clamp(min=0).unsqueeze(-1),
                    (_add * _mask).unsqueeze(-1))
            _last = getattr(_cm[-1], "copy_head", None)
            if _last is not None and getattr(_cm[-1], "last_read", None) is not None:
                logits = logits + _last(_cm[-1].last_read)
        if lg_adds:
            w = float(getattr(self, "index_w", 4.0))
            if isinstance(lg_adds[0], tuple):
                # byte-id mode: a scalar bonus on the retrieved byte's logit
                for ids, wgt in lg_adds:
                    # a retrieved id is a byte in 0..255 by construction, but a
                    # stale or empty slot can hand back anything; clamp so the
                    # scatter cannot address outside the vocabulary (that is a
                    # CUDA_ERROR_ASSERT, not a Python IndexError).
                    ids = ids.clamp_(0, logits.shape[-1] - 1)
                    logits.scatter_add_(
                        2, ids.unsqueeze(-1),
                        (w * wgt).unsqueeze(-1).to(logits.dtype))
            else:
                logits = logits + w * torch.cat(lg_adds, dim=1)
        return logits

    def predictive_coding_loss(self, bank_reads):
        """k-step-ahead: from the bank read at tile t, predict the summary at
        tile t+k. Forces the bank readout to carry information forward."""
        if len(bank_reads) < self.k_ahead + 1:
            return torch.zeros((), device=self.emb.weight.device)
        loss, count = 0.0, 0
        for t in range(len(bank_reads) - self.k_ahead):
            pred = self.pc_head(bank_reads[t])
            target = bank_reads[t + self.k_ahead].detach()
            loss = loss + torch.nn.functional.mse_loss(pred, target)
            count += 1
        return loss / max(1, count)

    def sleep_pass(self, bank_entries, mems, n_replay=32):
        """Offline consolidation: replay bank entries (newest-first) into the
        delta-rule state. The levels ARE the persistent fast weights."""
        if self.slow is None or not bank_entries or not mems:
            return {"replayed": 0}
        device = mems[0].device
        replayed = 0
        for i, entry in enumerate(reversed(bank_entries[-n_replay:])):
            z = entry.to(device)
            _ = self.slow.step(z, mems, replayed)
            replayed += 1
        return {"replayed": replayed, "levels": len(mems)}


def arch_from_state(state_dict):
    """Read the constructor arguments back out of a checkpoint's state dict.

    The checkpoints in ``/data/ornith-byte`` are not one size: the ``rebar8``
    lineage is ``d=128`` with four heads, ``ab_lean256`` is ``d=256`` with
    eight.  A sweep that assumes one of those loads the other at best by
    crashing on a size mismatch and at worst leaves the base at its
    constructor initialisation while grading graft weights, so the width is
    read from the tensors instead of from a flag's default.

    ``tile`` is not recoverable: it is not a parameter, so callers keep
    passing it.
    """
    if "emb.weight" not in state_dict:
        raise KeyError("not a Rebar6 state dict: no emb.weight")
    d = int(state_dict["emb.weight"].shape[1])
    layers = 1 + max(int(k.split(".")[1]) for k in state_dict
                     if k.startswith("blocks."))
    qn = state_dict.get("blocks.0.q_norm.weight")
    head_dim = int(qn.shape[0]) if qn is not None else 32
    if d % head_dim:
        raise ValueError(f"d={d} is not divisible by head_dim={head_dim}")
    return {"d": d, "layers": layers, "heads": d // head_dim}
