"""REBAR copy fix 2, STREAMING sub-chunk index timing (the MQAR cure).

copyfix.py solved FAR copy (aligned 3.33 vs no_copy 16.35 at 4K) but
MQAR-adjacent repeats (16-byte value 16-33 bytes back, WITHIN one 64B
tile) stayed ~18 nats: the tile-timing wrapper retrieves the whole tile
at tile START and stores at tile END, so a repeat whose source lives in
the same tile can never hit, the store has not happened yet.

Cure (mechanical, no curriculum): position-granular streaming stores.
Each 64B tile is processed in 8-byte sub-chunks; for every sub-chunk:
  1. RETRIEVE its keys against the index INCLUDING all previous
     sub-chunks' stores (earlier tiles AND earlier sub-chunks of this
     tile);
  2. STORE the sub-chunk's completed 8-grams (key at position p,
     value = byte p+1).
Within-tile repeats at distance >= 8 now hit (spec needs >= 16; the
gate never sees a same-sub-chunk self-match because retrieve precedes
store inside each sub-chunk).

Preserved from copyfix.py verbatim:
  * ByteIndex slot/fingerprint scheme, -1 sentinel keys are never
    stored (stores only receive positions >= 7) and never hit on
    retrieve (fp mismatch), exactly as v6.pack_keys intends;
  * dedupe-last-writer store (audit F1) and fp/seen semantics;
  * CopyGate zero-init identity at graft (g ~ sigmoid(-6) at step 0);
  * EXACT log-space mixing (logaddexp; no epsilon inside log()).
The LAST position of a tile keeps the original handling: a store needs
ids[p+1], so p = T-1 is never stored (min(c1, T-1) bound); middle-tile
last positions DO store (their next byte exists in the next tile), same
as copyfix.py's p_hi = min(t1, T-1).

CAUSALITY IS SACRED: sub-chunk c's retrieves see only stores from
sub-chunks < c, so a byte's hit flag never depends on bytes at or after
its own sub-chunk's stores, prefix logits stay bit-identical across
divergent streams (gold test in copyeval2_battery.py).
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ByteIndex:
    """8-gram key -> following byte id. Same slot/fingerprint scheme as
    v6.PersistentIndex, so key collisions cannot read each other."""

    def __init__(self, table_bits=18, device="cuda"):
        self.size = 1 << table_bits
        self.device = device
        self.nb = torch.zeros(self.size, dtype=torch.long, device=device)
        self.fp = torch.full((self.size,), -1, dtype=torch.long, device=device)
        self.seen = torch.zeros(self.size, 1, device=device)
        self.amb = torch.zeros(self.size, dtype=torch.bool, device=device)

    def store(self, keys, next_bytes):
        """keys (n,), next_bytes (n,), latest-wins, deduped (audit F1).

        A slot that ever sees two different continuations for the same
        key (within this batch or against the stored entry) is marked
        ambiguous forever: retrieve() then never hits it, so the copy
        gate cannot confidently reproduce a wrong continuation on a
        genuinely ambiguous 8-gram."""
        idx = keys % self.size
        order = torch.argsort(idx, stable=True)
        idx_s = idx[order]
        seen_now = {}
        for slot, k, v in zip(idx_s.tolist(), keys[order].tolist(),
                              next_bytes[order].tolist()):
            prev = seen_now.get(slot)
            if prev is not None and prev[0] == k and prev[1] != v:
                self.amb[slot] = True
            if slot not in seen_now:
                seen_now[slot] = (k, v)
            if bool(self.seen[slot]) and int(self.fp[slot]) == k \
                    and int(self.nb[slot]) != v:
                self.amb[slot] = True
        keep = torch.ones_like(idx_s, dtype=torch.bool)
        keep[:-1] = idx_s[:-1] != idx_s[1:]
        f = idx_s[keep]
        self.nb[f] = next_bytes[order][keep]
        self.fp[f] = keys[order][keep]
        self.seen[f] = 1.0

    def retrieve(self, keys):
        idx = keys % self.size
        hit = (self.seen[idx].squeeze(-1) > 0) & (self.fp[idx] == keys) \
            & ~self.amb[idx]
        return self.nb[idx], hit.float().unsqueeze(-1)


def stream_hits(model, ids, bidx, tile=None, sub=8, keys=None):
    """Causal per-position (hit, stored_next_byte) for one forward.

    STREAMING timing: each tile is processed in `sub`-byte sub-chunks.
    Per sub-chunk: retrieve (index includes ALL previous sub-chunks'
    stores, including this tile's earlier sub-chunks), then store this
    sub-chunk's completed 8-grams (key at position p, value = ids[p+1]).
    Within-tile repeats at distance >= 2*sub = 16 hit by construction
    (distance >= sub = 8 also hits; same-sub-chunk never does).

    Sentinel discipline (v6.pack_keys): keys at positions 0..6 are -1;
    stores only receive positions >= 7, and a -1 key can never
    fingerprint-match a stored key, so head positions never hit.

    keys= overrides pack_keys(ids). A scanned window is not a stream head:
    its opening positions have real 8-grams that reach into the previous
    window, and pack_keys would blank them.
    """
    tile = tile or model.tile
    B, T = ids.shape
    # A caller-supplied `keys` is a scanned window, not a stream head: its
    # opening positions have real 8-grams that reach into the previous
    # window, so the p >= 7 store floor (which exists only to keep pack_keys'
    # -1 head sentinels out of the table) must not be applied. Sentinel keys
    # can still appear anywhere in a scanned window (padded columns are
    # masked to -1), so they are filtered explicitly instead.
    scanned = keys is not None
    if not scanned:
        keys = model.pack_keys(ids)
    hits = torch.zeros(B, T, device=ids.device)
    nbs = torch.zeros(B, T, dtype=torch.long, device=ids.device)
    for t0 in range(0, T, tile):
        t1 = min(t0 + tile, T)
        for c0 in range(t0, t1, sub):
            c1 = min(c0 + sub, t1)
            # 1. retrieve this sub-chunk against everything stored so far
            nb, hit = bidx.retrieve(keys[:, c0:c1].reshape(-1))
            hits[:, c0:c1] = hit.view(B, c1 - c0)
            nbs[:, c0:c1] = nb.view(B, c1 - c0)
            # 2. store completed 8-grams of this sub-chunk:
            #    position p in [max(c0,7), min(c1, T-1)); value ids[p+1].
            #    p >= 7 keeps the -1 sentinel keys out of the table;
            #    p < T-1 mirrors copyfix.py: the last stream position has
            #    no next byte. Middle-of-tile last positions DO store
            #    (their next byte is the next tile's first byte).
            p_lo = c0 if scanned else max(c0, 7)
            p_hi = min(c1, T - 1)
            if p_hi > p_lo:
                wk = keys[:, p_lo:p_hi].reshape(-1)
                nbv = ids[:, p_lo + 1:p_hi + 1].reshape(-1)
                if scanned:
                    real = wk != -1
                    wk, nbv = wk[real], nbv[real]
                bidx.store(wk, nbv)
    return hits, nbs


class CopyGate(nn.Module):
    """Per-position learned gate for output mixing. Zero-init final layer,
    fixed -6 bias: g ~ 0.0025 at init => the model starts clean."""

    def __init__(self, d_emb=128, vocab=260, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab + d_emb + 1, hidden), nn.GELU(),
            nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, base_logprobs, nb_emb, hit):
        """base_logprobs (N,vocab), nb_emb (N,d), hit (N,1) -> g (N,1)."""
        x = torch.cat([base_logprobs, nb_emb, hit], dim=-1)
        return torch.sigmoid(self.net(x) - 6.0)


def mixed_log_probs(base_logits, targets_next, hit, g, targets=None, vocab=260):
    """EXACT log-space mixture, evaluated at `targets` (the true next bytes).

    p(t) = (1-gh) p_base(t) + gh [t == stored]; computed as
    log((1-gh) p_base(t)) (+) log(gh) when t == stored, so no epsilon ever
    floors tiny probabilities (a +1e-9 eps inside log() silently clamps
    p_target at e^-20.7, fatal on batteries whose p_target underflows).
    """
    base_lp = F.log_softmax(base_logits.float(), dim=-1)
    g_eff = (g * hit).squeeze(-1)                    # (N,)
    lp = base_lp + torch.log1p(-g_eff)[:, None]       # base part everywhere
    if targets is None:
        return lp  # caller wants per-vocab log-probs (unused)
    lp_t = lp.gather(1, targets[:, None]).squeeze(1)
    match = (targets_next == targets) & (g_eff > 0)
    lp_t = torch.where(match,
                       torch.logaddexp(lp_t, torch.log(g_eff + 1e-45)),
                       lp_t)
    return lp_t


def mixed_lp_full(base_logits, nb, hit, g, vocab=260):
    """Full (N, vocab) mixed log-probs, the per-slot inverse of
    mixed_log_probs, used only for bit-exact prefix comparisons in the
    causality gold test. No epsilon floors; non-hit rows are untouched
    (torch.where guards the log(g_eff) branch, so logaddexp never runs
    on a miss)."""
    lp = F.log_softmax(base_logits.float(), dim=-1)
    g_eff = (g * hit).squeeze(-1)                    # (N,)
    lp = lp + torch.log1p(-g_eff)[:, None]
    h = g_eff > 0
    stored = nb.clamp(0, vocab - 1)
    lp_st = lp.gather(1, stored[:, None]).squeeze(1)
    upd = torch.where(h,
                     torch.logaddexp(lp_st, torch.log(g_eff + 1e-45)),
                     lp_st)
    return lp.scatter(1, stored[:, None], upd[:, None])


def farcopy_stream(model, va, phrase, put, at=4096, length=4300):
    """runv4.make_variant, device-agnostic clone (no import of runv4's dev)."""
    buf, i, n = [], 0, 0
    while n < length:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:length].clone()
    s[at:at + 64] = phrase
    if put:
        s[64:128] = phrase
    return s[None]


def mqar_stream(va, ph, d, fresh_phrase=None, length=960):
    """MQAR-adjacent probe stream: 16-byte value at [64,80); a repeat of
    the value at [64+d, 64+d+16), or `fresh_phrase` there for the
    fresh-phrase FLOOR battery. d in [16, 33] keeps the repeat within
    one 64B tile of the value (tile [64,128) when d <= 48)."""
    buf, i, n = [], 0, 0
    while n < length:
        buf.append(torch.as_tensor(va[i % len(va)][0]))
        n += buf[-1].shape[0]
        i += 1
    s = torch.cat(buf)[:length].clone()
    s[64:64 + 16] = ph
    s[64 + d:64 + d + 16] = fresh_phrase if fresh_phrase is not None else ph
    return s[None]


class StreamingCopyMixer:
    """Incremental copy-gate mixing for byte-at-a-time decode.

    Mirrors stream_hits timing exactly: stores for sub-chunk c are
    applied only once every position in c has been retrieved
    against, so a position never sees its own sub-chunk's stores.
    Feed ids in order via observe(); row() returns mixed log-probs
    for predicting the next byte after the observed ids."""

    def __init__(self, model, sub=8):
        self.m = model
        self.sub = sub
        self.bidx = ByteIndex(device=model.emb.weight.device)
        self.ids = []
        self.stored_upto = 0

    def observe(self, byte_id):
        self.ids.append(int(byte_id))

    def _keyrow(self):
        ids = torch.tensor([self.ids], dtype=torch.long,
                           device=self.bidx.device)
        return self.m.pack_keys(ids)[0]

    def _apply_stores(self, upto_sub):
        if upto_sub <= self.stored_upto or len(self.ids) < 2:
            return
        keys = self._keyrow()
        ids_t = torch.tensor(self.ids, dtype=torch.long,
                             device=self.bidx.device)
        for c in range(self.stored_upto, upto_sub):
            lo = max(c * self.sub, 7)
            hi = min((c + 1) * self.sub, len(self.ids) - 1)
            if hi > lo:
                self.bidx.store(keys[lo:hi], ids_t[lo + 1:hi + 1])
        self.stored_upto = upto_sub

    def row(self, logits_row):
        """Mixed log-probs (vocab,) for the next byte, or raw
        log-probs when no copy hit applies at this position."""
        if len(self.ids) < 8:
            return F.log_softmax(logits_row.float(), dim=-1)
        t = len(self.ids) - 1
        self._apply_stores(t // self.sub)
        keys = self._keyrow()
        nb, hit = self.bidx.retrieve(keys[t:t + 1])
        if not bool(hit.any()):
            return F.log_softmax(logits_row.float(), dim=-1)
        lp = F.log_softmax(logits_row.float().unsqueeze(0), dim=-1)
        g = self.m.copy_gate(lp, self.m.emb(nb), hit.float())
        return mixed_lp_full(logits_row.float().unsqueeze(0), nb, hit, g)[0]
