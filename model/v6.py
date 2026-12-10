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
import sys

import numpy as np
import torch
import torch.nn as nn
from functools import partial
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from v5 import Rebar5  # noqa: E402
from v2 import TILE   # noqa: E402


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


def keep_keys(wk, wv, wlim, sink=0):
    """The keys and values that survive a tile join.

    Truncating to the most recent `wlim` keys is window attention without its
    sink, which is the configuration StreamingLLM shows collapsing once the text
    passes the cache size: the model has to put its attention somewhere, so it
    dumps it on the first tokens it ever saw, and deleting those leaves the softmax
    denominator short and the distribution wrong. Keeping the first `sink` keys
    beside the recent ones restores that anchor.

    `sink=0` is the old arithmetic exactly, bit for bit, because a model that never
    sets it must be identical to every run before this existed - the same rule
    `win_kv` inherited. The sink is clamped to `wlim - 1` so a sink larger than the
    window still leaves one recent key, rather than silently showing the model a
    past that ends before the text it is reading.
    """
    if wk.shape[2] <= wlim:
        return wk, wv
    sink = max(0, min(int(sink or 0), int(wlim) - 1))
    if sink <= 0:
        return wk[:, :, -wlim:], wv[:, :, -wlim:]
    recent = int(wlim) - sink
    return (torch.cat([wk[:, :, :sink], wk[:, :, -recent:]], dim=2),
            torch.cat([wv[:, :, :sink], wv[:, :, -recent:]], dim=2))


def _pool_groups(t, rate):
    """Mean-pool the key axis in consecutive groups of `rate`.

    The last group may be shorter than `rate`, and it is averaged over the
    positions it actually has. Padding it with zeros would drag the summary
    toward the origin, and a summary is something a later read attends over: a
    zero vector is not a neutral stand-in for no bytes here, it is evidence that
    every byte here was zero.
    """
    rate = int(rate)
    if rate <= 1:
        return t
    L = t.shape[2]
    n = (L + rate - 1) // rate
    if n * rate == L:
        return t.reshape(t.shape[0], t.shape[1], n, rate, t.shape[3]).mean(3)
    cut = (n - 1) * rate
    head = t[:, :, :cut].reshape(t.shape[0], t.shape[1], n - 1, rate,
                                 t.shape[3]).mean(3)
    tail = t[:, :, cut:].mean(dim=2, keepdim=True)
    return torch.cat([head, tail], dim=2)


def compress_carry(wk, wv, wlim, sink=0, slots=0, rate=2,
                    conv=None, evicted=None):
    """The keys and values that survive a tile join, with the evicted middle kept
    as a summary rather than deleted.

    `keep_keys` keeps the sink and the recent window and deletes everything
    between them, and that deletion is the whole of the reach problem: a byte
    that scrolled out of the window did not become less relevant, it became
    unreachable, and beyond one window the deleted region is most of the
    document. Compressive Transformer's answer is to carry a summarised copy of
    what leaves the window instead of nothing, which is what this does. The bank
    a caller then attends over is [sink][summaries][recent], in that temporal
    order, so a mask that treats every carried key as a real byte of the stream
    stays correct and the attention needs no change.

    `slots=0` returns `keep_keys` unchanged, bit for bit, because a model that
    never sets it must be identical to every run before this existed - the same
    rule `win_kv` and `sink` inherited, and the reason the default can be added
    without touching a published number.

    What this does not do is train the summaries. This is the join, which
    decides what exists; the attention-reconstruction loss that makes a summary
    worth reading belongs in the block, and until it is there these slots are
    carried but not taught. `summary_tiles` is exposed for that reason only once the
    loss exists to justify it.
    """
    if wk.shape[2] <= wlim:
        return wk, wv
    sink = max(0, min(int(sink or 0), int(wlim) - 1))
    slots = max(0, int(slots or 0))
    if slots <= 0:
        return keep_keys(wk, wv, wlim, sink)
    recent = int(wlim) - sink
    end = wk.shape[2] - recent
    pieces_k, pieces_v = [], []
    if sink:
        pieces_k.append(wk[:, :, :sink])
        pieces_v.append(wv[:, :, :sink])
    if end > sink:
        body_k = wk[:, :, sink:end]
        body_v = wv[:, :, sink:end]
        if evicted is not None:
            # What the join discarded, handed back rather than re-derived. The rule
            # for which bytes leave the window lives here and nowhere else, so a
            # caller that needs them for a loss must not compute its own copy: two
            # copies of that rule is how a reconstruction loss starts training
            # against a region the join did not actually throw away.
            evicted.append((body_k, body_v))
        if conv is not None:
            # A learned summary replaces the fixed one. The conv is given the
            # evicted region and nothing else, so what a summary can know is
            # bounded by what was evicted - never by the question.
            pieces_k.append(conv(body_k)[:, :, -slots:])
            pieces_v.append(conv(body_v)[:, :, -slots:])
        else:
            pieces_k.append(_pool_groups(body_k, rate)[:, :, -slots:])
            pieces_v.append(_pool_groups(body_v, rate)[:, :, -slots:])
    pieces_k.append(wk[:, :, -recent:])
    pieces_v.append(wv[:, :, -recent:])
    return torch.cat(pieces_k, dim=2), torch.cat(pieces_v, dim=2)


def copy_candidates(ids, n):
    """The byte that followed the last previous occurrence of each n-gram.

    The hardwired half of an induction head: no attention has to learn to find
    the match, because the match is computed exactly on the ids. For each
    position, take the n-gram ending there, find its most recent previous
    occurrence, and name the byte that followed it. Positions with no previous
    occurrence get candidate -1 (no bonus anywhere). Sorted rather than a
    pairwise matrix, so a 16k window costs a sort, not a 16k-by-16k boolean.

    Returns (candidate (B, T) long with -1 for none).
    """
    n = int(n)
    if n < 1 or n > 8:
        raise ValueError("copy n-gram must be 1..8, got %r" % (n,))
    B, T = ids.shape
    codes = torch.zeros(B, T, dtype=torch.int64, device=ids.device)
    for k in range(n):
        shifted = torch.full_like(ids, -1)
        if k == 0:
            shifted = ids
        elif T > k:
            shifted[:, k:] = ids[:, :T - k]
        codes = codes * 261 + (shifted + 1)
    if T > n - 1:
        # Partial n-grams at the head get unique codes so they never match.
        codes[:, :n - 1] = -(torch.arange(1, n, device=ids.device).unsqueeze(0) + 1)
    order = torch.argsort(codes, dim=1, stable=True)
    sc = torch.gather(codes, 1, order)
    same = sc[:, 1:] == sc[:, :-1]
    prev_sorted = torch.where(same, order[:, :-1],
                              torch.full_like(order[:, :-1], -1))
    prev_idx = torch.full((B, T), -1, dtype=torch.long, device=ids.device)
    prev_idx.scatter_(1, order[:, 1:], prev_sorted)
    cand = torch.full((B, T), -1, dtype=torch.long, device=ids.device)
    valid = prev_idx >= 0
    if bool(valid.any()):
        nxt = (prev_idx.clamp(min=0) + 1).clamp(max=T - 1)
        got = torch.gather(ids, 1, nxt)
        cand = torch.where(valid, got, cand)
    return cand


class SummaryConv(nn.Module):
    """The learned compressor: a group of evicted keys becomes one summary.

    Mean pooling is a fixed summary, which is why it is the control and not the
    mechanism. There is no parameter for a loss to move, so a reconstruction loss
    over pooled summaries trains nothing - and it would read as a null result for
    the idea rather than for the implementation. Compressive Transformer's answer
    is a 1D convolution whose kernel and stride both equal the rate, and that is
    the cheapest parameterised form mapping a group of positions to one. It is
    also the only form whose summary can be wrong in a way a loss can fix.

    The tail is dropped rather than padded. A group shorter than the kernel has no
    conv output, and inventing one by repeating the last key would be a claim about
    the document that the document did not make. The mean path keeps its short tail
    because a mean over what is there is still an honest summary of it; a conv over
    what is not there is not.
    """

    def __init__(self, d, rate, rates=None):
        super().__init__()
        self.rate = max(1, int(rate))
        # One conv per deployed rate (Activation Beacon randomises the ratio per
        # step, so one checkpoint has to serve several). The construction rate's
        # conv is also registered as `conv`, the name every existing checkpoint
        # carries, so a single-rate file loads into a multi-rate module through
        # that alias rather than dropping the compressor as unexpected keys.
        self.rates = sorted({max(1, int(r)) for r in (rates or [self.rate])}
                            | {self.rate})
        self.convs = nn.ModuleDict({
            str(r): nn.Conv1d(int(d), int(d), kernel_size=r, stride=r)
            for r in self.rates})
        self.conv = self.convs[str(self.rate)]

    def forward(self, t, rate=None):
        """(B, H, T, D) -> (B, H, T // rate, D), with the tail dropped.

        `rate` defaults to the rate the join last selected, which is how the
        trainer's per-step randomisation reaches this module without changing
        the call sites `compress_carry` and the reconstruction term share.
        """
        r = max(1, int(rate or self.rate))
        c = self.convs[str(r)] if str(r) in self.convs else self.conv
        B, H, T, D = t.shape
        n = T // r
        if n == 0:
            return t[:, :, :0]
        head = t[:, :, : n * r]
        y = c(head.reshape(B * H, D, n * r))
        return y.reshape(B, H, n, D)


def recon_loss(ev_k, ev_v, s_k, s_v, probes=64, sample=256):
    """What attention over the evicted keys would have produced, from the summaries.

    A summary is useless if reading it does not recover what reading the evicted
    region would have given. So this asks that directly: take positions from the
    evicted region, let each attend over the evicted region, and compare that output
    with what the same position gets by attending over the summaries instead. The
    target is what the model would have seen; the prediction is what it can see now.

    Both sides are computed from what was evicted, so no query from the live text
    enters and a summary cannot be tuned to a question it has not been asked yet.

    The evicted tensors are detached inside this function because Compressive
    Transformer found that letting the compression loss gradient into the main
    network prevents learning. The caller must additionally pass summaries computed
    from a detached copy, since a summary is normally differentiable back through
    its own input; the two halves are gated separately, and the second is the one
    that leaks silently.

    Sampled rather than exhaustive: the evicted region is the document minus a
    window, and a dense attention over it would cost more than the run it is meant
    to improve. Sampling makes this a noisy estimate of the same quantity, which is
    what a stochastic training step wants anyway.
    """
    if ev_k.shape[2] == 0 or s_k.shape[2] == 0:
        return ev_k.sum() * 0.0
    ev_k, ev_v = ev_k.detach(), ev_v.detach()
    L = ev_k.shape[2]
    if L > int(sample):
        idx = torch.randperm(L, device=ev_k.device)[: int(sample)]
        ev_k, ev_v = ev_k[:, :, idx], ev_v[:, :, idx]
    q = ev_k
    if q.shape[2] > int(probes):
        pidx = torch.randperm(q.shape[2], device=q.device)[: int(probes)]
        q = q[:, :, pidx]
    scale = 1.0 / math.sqrt(ev_k.shape[-1])
    want = torch.softmax(q @ ev_k.transpose(-1, -2) * scale, -1) @ ev_v
    got = torch.softmax(q @ s_k.transpose(-1, -2) * scale, -1) @ s_v
    return (want - got).pow(2).mean()


def recon_term(weight, parts):
    """The step's reconstruction term, or None when nothing asked for one.

    None and not zero, because that is the difference between a feature that is off
    and a feature that is on and doing nothing: a zero enters the backward as a
    zero-gradient leaf, and the run reports a null result for a mechanism that was
    never connected. The trainer decides the weight once, in set_geometry, and this
    refuses to invent one.
    """
    if not weight or not parts:
        return None
    return float(weight) * torch.stack(list(parts)).mean()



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
            nn.init.constant_(self.ptr_gate.bias, 2.0)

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
                emb_override=None, pos_off=None, valid=None):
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
        """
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
        for ti, (t0, t1) in enumerate(tiles):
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
            vt = None if valid is None else valid[:, t0:t1]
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
            for _pass in range(npass):
                hs = []
                newkv = []
                for li, blk in enumerate(self.blocks[:nblk]):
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
                        if base.dim() == 2:      # the v2 builder indexes (T, K)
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
                    hs.append(x)
                    newkv.append((k, v))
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
            if sink is None:
                outs.append(x)
            else:
                sink(t0, t1, torch.nn.functional.linear(self.norm(x), self.emb.weight))
            need_z = (self.slow is not None or self.pool is not None
                      or self.zp_w is not None or self.use_index)
            if need_z:
                if self.zp_w is not None:
                    # z = (1-g) * last layer + g * the learned cross-layer
                    # mixture, so gate 1 reproduces the ungated path exactly
                    # and gate 0 reduces the read to the final layer alone.
                    # only the blocks that actually ran contribute; with depth_blocks
                    # == len(blocks) this is exactly the original softmax
                    sel = self.zp_w[:len(hs)]
                    w = torch.softmax(sel, dim=0)
                    z_mix = sum(w[l] * _tmean(hs[l], vt) for l in range(len(hs)))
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
                keep = (local % TILE) >= (int(getattr(self, "key_order", 8)) - 1)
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
                    sel = sel[keys[:, t0 + sel][0] != -1]
                    if sel.numel():
                        wk = keys[:, t0 + sel]
                        nxt = ids[:, t0 + sel + 1]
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
                            positions=(t_off + t0 + sel).repeat(B))
                elif (t1 - t0) % TILE == 0 and hs:
                    nsub = (t1 - t0) // TILE
                    sub = [hh.view(B, nsub, TILE, self.d).mean(dim=2) for hh in hs]
                    if self.zp_w is not None:
                        w = torch.softmax(self.zp_w, dim=0)
                        z_sub = sum(w[l] * sub[l] for l in range(len(sub)))
                    else:
                        z_sub = sub[-1]
                    zs = torch.tanh(z_sub)[:, (local // TILE)[keep]].reshape(-1, self.d)
                else:
                    nsel = int(keep.sum())
                    zs = z.detach().unsqueeze(1).expand(B, nsel, self.d).reshape(-1, self.d)
                if mode == "tile":
                    wk = keys[:, t0:t1][:, keep]
                    persistent_index.store(
                        wk.reshape(-1), zs,
                        positions=(t_off + t0
                                   + keep.nonzero(as_tuple=True)[0]).repeat(B))

        if state_out is not None:
            # Everything the next window needs, detached: the KV window that
            # carries attention across the join, the bank, the slow-path
            # memory matrices and read vector, and the absolute position.
            state_out.update({
                "wbufs": [(None if k is None else k.detach(),
                           None if v is None else v.detach()) for k, v in wbufs],
                "bank": None if bank is None else bank.detach(),
                "read_vec": read_vec.detach(),
                "mems": None if mems is None else [m.detach() for m in mems],
                # fast-weight state, detached like everything else the next
                # window needs
                "mem": None if mem is None else [
                    (None if m_ is None else (m_[0].detach(), m_[1].detach()))
                    for m_ in mem_states],
                "tile_idx": tile_base + len(tiles),
                "t": t_off + T,
            })

        if sink is not None:
            # Long prefill scores each tile and drops it, so a multi-mebibyte
            # stream does not hold sequence x vocabulary activations at once.
            return None, bank_reads
        h = torch.cat(outs, dim=1)
        logits = torch.nn.functional.linear(self.norm(h), self.emb.weight)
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
            # ids already carry the whole past.
            B, T = ids.shape
            if state is None or not state.get("_ptr_started"):
                self._ptr_hist = []
                if state is not None:
                    state["_ptr_started"] = True
            hist = getattr(self, "_ptr_hist", []) or []
            q = self.ptr_q(h)
            k_cur = self.ptr_k(h)
            keys = torch.cat([hk for hk, _hi in hist] + [k_cur], dim=1) \
                if hist else k_cur
            past_ids = torch.cat([hi for _hk, hi in hist] + [ids], dim=1) \
                if hist else ids
            off = past_ids.shape[1] - T
            scores = torch.matmul(q, keys.transpose(1, 2)) / (self.d ** 0.5)
            spos = torch.arange(keys.shape[1], device=ids.device)
            tpos = off + torch.arange(T, device=ids.device)
            allowed = spos.view(1, 1, -1) < tpos.view(1, -1, 1)
            scores = scores.masked_fill(~allowed, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            attn = torch.where(allowed, attn, torch.zeros_like(attn))
            cand = torch.zeros_like(past_ids)
            cand[:, :-1] = past_ids[:, 1:]
            copy_dist = torch.zeros_like(logits)
            copy_dist.scatter_add_(
                2, cand.unsqueeze(1).expand(B, T, -1).clamp(min=0), attn)
            g = torch.sigmoid(self.ptr_gate(h))
            p = g * torch.softmax(logits, dim=-1) + (1.0 - g) * copy_dist
            logits = torch.log(p + 1e-9)
            self._ptr_hist = hist + [(k_cur.detach(), ids.detach())]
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
        return logits, bank_reads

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
