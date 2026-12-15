"""Per-byte decode over the keys the model actually attends to.

Rebar6.forward re-runs every tile of the prefix on every call, so decoding one
byte at context L costs a forward over all L positions: measured 8.42 ms per
byte at 512 bytes against 9.15 us per byte for bulk prefill.

What a position may look at is bounded, and _attn_mask already says how: every
sink, then the band [64*floor(i/64) - 128, i] where i is the row inside the
1024-byte block. The band is at most 193 keys whatever the context length, so
a stepper that carries those keys and feeds one byte at a time does the same
arithmetic as a full prefill without redoing it.

bench_cached.py compares every position up to 1500 bytes, across the 1024-byte
block boundary, before any timing is quoted.

Not carried: the slow path and the persistent index. The lean checkpoint has
neither (levels 0, use_index False); a checkpoint with them would also need
their per-block reads and writes replayed here.

Compiled repeats the same arithmetic through torch.compile, which folds the
roughly 120 python-level operations per call into one graph. Measured 09/12/26
on identical arithmetic - the same weights with the tile-keyed grafts stripped
so both sides step the same thing - at 1,466 us per byte traced against 4,146
eager, 2.8x, on a CPU shared with a training run. The 18.4-against-103 this
paragraph used to quote is a different machine and a different assembly, and
bench_cached.py, which it names as the equality harness, is not in this tree.
The equality is checked by model/kvcache_test.py instead: the traced path is
allowed 1e-4 of float reassociation and no more, and it refuses a checkpoint
whose grafts it does not carry.
"""
import torch

KEEP = 200  # smallest comfortable carry: window 128 + band 64, rounded up


def keep_for(window: int, band: int) -> int:
    """Carry width holding every key any byte may see, for this window.

    The 200 above was sized for window 128 and silently under-sizes any
    larger window, which drops keys the mask still expects and answers from
    a truncated past rather than failing.
    """
    return max(KEEP, int(window) + int(band) + 8)


def visible_from(t: int, tile: int, window: int, band: int) -> int:
    """Oldest absolute position the byte at t may attend to."""
    t_off = (t // tile) * tile
    anchor = t_off + band * ((t - t_off) // band)
    return anchor - window


def band_end(t: int, tile: int, band: int) -> int:
    """First position whose anchor differs from the byte at t's anchor."""
    t_off = (t // tile) * tile
    return min(t_off + tile, t_off + band * ((t - t_off) // band + 1))


def _step(ids, kb, vb, pos, model, mask=None):
    """ids (1,n), kb/vb (L,1,H,m,D) or None, pos (n,) -> logits, new k, new v.

    Stateless, so torch traces it once and the buffers stay with the caller.
    ``mask`` is the fixed-width carry's visibility mask (report §99); None means
    the carried keys are exactly the visible ones, which is what Stepper passes.
    """
    x = model.emb(ids)
    ks, vs = [], []
    for li, blk in enumerate(model.blocks):
        x, k, v = blk(x, pos,
                      None if kb is None else kb[li],
                      None if vb is None else vb[li],
                      mask=mask)
        ks.append(k)
        vs.append(v)
    logits = torch.nn.functional.linear(model.norm(x), model.emb.weight)
    return logits, torch.stack(ks), torch.stack(vs)


class Stepper:
    def __init__(self, model, window: int = 128, band: int = 64,
                 keep: "int | None" = None, _grafts_ok: bool = False):
        if not _grafts_ok:
            # The plain stepper carries no tile-keyed state: blocks are
            # called without bank/slow/pool/zp inputs, so on a grafted
            # assembly it answers from a different past than the full
            # forward - silently (measured 0.13 nats on the lean gate
            # once forward began building the exact-layer bank).
            # Refuse here; SlowStepper (which passes _grafts_ok) carries them.
            _bad = ([n for n in ("slow", "pool", "zp_w")
                     if getattr(model, n, None) is not None]
                    + (["bank (has_bank)"] if getattr(model, "has_bank", False)
                       else [])
                    + (["mem"] if getattr(model, "mem", None) is not None
                       else [])
                    + (["pointer_head"] if int(getattr(model, "pointer_head", 0) or 0)
                       else []))
            if _bad:
                raise NotImplementedError(
                    "the plain stepper does not carry %s; use SlowStepper "
                    "for a checkpoint that has them" % ", ".join(_bad))
        self.m = model
        self.dev = next(model.parameters()).device
        self.tile = int(getattr(model, "tile", 1024))
        self.window, self.band = window, band
        # A speculative round appends k bytes and gives back the rejected ones, so
        # the buffer has to hold the visible window (window + band) plus a whole
        # round. KEEP covers width 32 only: at width 64 the loop stops reproducing
        # serial greedy at byte 73 with 200 or 224 keys, and is exact at 256.
        self.keep = keep_for(window, band) if keep is None else int(keep)
        self.t = 0
        self.k = [None] * len(model.blocks)
        self.v = [None] * len(model.blocks)
        self.k0 = 0  # absolute position of the oldest carried key

    def visible_from(self) -> int:
        """Oldest absolute position the next byte may attend to."""
        return visible_from(self.t, self.tile, self.window, self.band)

    def band_end(self) -> int:
        """First absolute position whose anchor differs from the next byte's.

        _attn_mask anchors every row to its own 64-byte group, so rows in one
        call must share a group or the rows after the first look further back
        than they should. That caps a block call at 64 bytes.
        """
        return band_end(self.t, self.tile, self.band)

    def _carry_mask(self, T, sinks, kc, dev):
        """(1,1,T,sinks+kc+T) visibility for a carry the stepper pre-sliced.

        The carry handed to a block starts at visible_from(), so every carried
        key is one this row may attend. The block's own mask assumes the carry
        ends at a tile boundary and would re-apply the window locally, hiding
        the oldest band of keys that were already admitted. Sinks and the
        in-block causal triangle are the same as the block's rule.
        """
        idx = torch.arange(T, device=dev)
        return torch.cat([
            torch.ones(T, sinks + kc, dtype=torch.bool, device=dev),
            idx[None, :] <= idx[:, None]], dim=1)[None, None]

    def chunk(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (1, n) -> logits (1, n, vocab), split at band edges."""
        out, i = [], 0
        while i < ids.shape[1]:
            j = min(ids.shape[1], i + self.band_end() - self.t)
            out.append(self.byte(ids[:, i:j]))
            i = j
        return out[0] if len(out) == 1 else torch.cat(out, dim=1)

    @torch.no_grad()
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (1, k) int64 -> logits (1, k, vocab) for the new positions.

        k must fit inside one band; use chunk() rather than calling this with a
        longer run, because the rows after the first would see too far back.
        """
        m = self.m
        if self.t + ids.shape[1] > self.band_end():
            raise ValueError(
                f"{ids.shape[1]} bytes from {self.t} crosses the band edge at "
                f"{self.band_end()}; call chunk() instead")
        lo = self.visible_from()
        cut = 0 if self.k[0] is None else max(0, lo - self.k0)
        x = m.emb(ids)
        pos = torch.arange(self.t, self.t + ids.shape[1], device=self.dev)
        new = []
        masks = {}
        for li, blk in enumerate(m.blocks):
            if self.k[li] is None or cut >= self.k[li].shape[2]:
                wk = wv = None
            else:
                wk, wv = self.k[li][:, :, cut:], self.v[li][:, :, cut:]
            mask = None
            if wk is not None and wk.shape[2] > blk.window:
                key = (blk.sinks, wk.shape[2])
                mask = masks.get(key)
                if mask is None:
                    mask = masks[key] = self._carry_mask(
                        ids.shape[1], blk.sinks, wk.shape[2], self.dev)
            x, kk, vv = blk(x, pos, wk, wv, mask=mask)
            new.append((kk, vv))
        if self.k[0] is None:
            self.k0 = self.t
        for li, (kk, vv) in enumerate(new):
            if self.k[li] is None:
                self.k[li], self.v[li] = kk, vv
            else:
                self.k[li] = torch.cat([self.k[li], kk], dim=2)
                self.v[li] = torch.cat([self.v[li], vv], dim=2)
        n = self.k[0].shape[2]
        if n > self.keep:
            drop = n - self.keep
            for li in range(len(self.k)):
                self.k[li], self.v[li] = self.k[li][:, :, drop:], self.v[li][:, :, drop:]
            self.k0 += drop
        self.t += ids.shape[1]
        return torch.nn.functional.linear(m.norm(x), m.emb.weight)


class SlowStepper(Stepper):
    """Stepper for the full Rebar6 assembly under the decoder doctrine.

    Carries everything Stepper carries plus the tile-keyed grafts: the z
    summary per 64-byte tile, the bank those summaries append to, the
    slow-path delta-rule states, and the next-tile read injection. A window
    of a tile-keyed graft must be tile-aligned, so the tile closes at each
    64-byte boundary and a partial tile's z stays pending until its last byte
    arrives, which reproduces the tile loop exactly, because in the full
    forward a partial tile's z is only consumed by positions beyond the tile,
    and by the time any position needs it the tile is complete.

    Not carried: the persistent index (the doctrine config is use_index=False),
    a `mem` fast-weight graft, an attached engram, and n_passes > 1. Equality
    is checked the bench_cached way: per-position logits plus a greedy decode
    against the full forward.
    """

    def __init__(self, model, window=128, band=64, keep=None):
        super().__init__(model, window, band, keep, _grafts_ok=True)
        m = self.m
        if getattr(m, "use_index", False):
            raise ValueError("decoder doctrine: build with use_index=False")
        if getattr(m, "mem", None) is not None:
            raise NotImplementedError("the mem fast-weight graft is not carried")
        # A pointer head is carried: _ptr_apply accumulates ptr_k keys across
        # byte calls and mixes the copy distribution exactly as the full
        # forward's _head_biases does. Parity is gated in model/kvcache_test.py;
        # before that machinery existed this class refused the model outright,
        # which forced every pointer evaluation into repfill (the whole prompt
        # re-run per generated byte, ~35x the stepper's cost at 8k).
        if int(getattr(m, "summary_tiles", 0) or 0) > 0:
            # The carry here is a ring of the last `keep` keys, which is the same
            # past as the join only while the join deletes everything it does not
            # keep. A model carrying summaries keeps bytes this ring has already
            # dropped, so decoding it here would answer from a different past than
            # the one it was trained to read - silently, and in the direction that
            # looks better. Refused rather than approximated: re-prefilling has no
            # carry to get wrong, so `--decode repfill` scores it correctly.
            raise NotImplementedError(
                "this model carries %d summarised slots at the tile join "
                "(summary_tiles); the stepper's carry is a ring without "
                "summaries, so it would answer from a different past. Score it "
                "with --decode repfill" % int(m.summary_tiles))
        if getattr(m, "engram", None) is not None:
            raise NotImplementedError("an attached engram is not carried")
        if int(getattr(m, "n_passes", 1)) != 1:
            raise NotImplementedError("n_passes > 1 is not carried")
        if str(getattr(m, "think_mode", "off") or "off") != "off" \
                and int(getattr(m, "think_steps", 1)) > 1:
            raise NotImplementedError("think_steps > 1 is not carried")
        g = ({n: m.gates.value(n) for n in m.gates.names}
             if hasattr(m, "gates") else {})
        self.g = {n: (v.detach().to(self.dev).reshape(())
                      if torch.is_tensor(v)
                      else torch.tensor(float(v), device=self.dev))
                  for n, v in g.items()}
        self.one = torch.ones((), device=self.dev)
        self.bank = None
        self.mems = (m.slow.fresh_mems(1, self.dev, m.emb.weight.dtype)
                     if m.slow is not None else None)
        self.read_vec = (torch.zeros(1, m.d, device=self.dev)
                         if m.slow is not None else None)
        self.n_blocks = len(m.blocks)
        self.need_z = (m.slow is not None or m.pool is not None
                        or getattr(m, "zp_w", None) is not None
                        or getattr(m, "has_bank", False))
        self.tile_sums = None   # per-layer byte sums of the open tile
        self.tile_x = []        # final-layer bytes of the open tile (zrows)
        self.tile_n = 0
        self._ptr_hist = []     # (ptr_k keys, ids) per byte call; pointer models only

    def _close_tile(self):
        m = self.m
        if not self.need_z:
            # Nothing to summarise on this assembly, but the open tile still
            # has to close: leaving tile_n at the tile size makes the next
            # call cross the edge and raise "a call crossed a tile edge".
            self.tile_sums = None
            self.tile_x = []
            self.tile_n = 0
            return
        means = [s / self.tile_n for s in self.tile_sums]
        if getattr(m, "zp_w", None) is not None:
            # gate 1 reproduces the ungated softmax mix; gate 0 reduces the
            # read to the final layer alone, same arithmetic as forward()
            sel = m.zp_w[:len(means)]
            w = torch.softmax(sel, dim=0)
            z_mix = sum(w[l_] * means[l_] for l_ in range(len(means)))
            g_zp = self.g.get("zp", self.one)
            z = (1.0 - g_zp) * means[-1] + g_zp * z_mix
        else:
            z = means[-1]
        z = torch.tanh(z)
        self.bank = (z[:, None, :] if self.bank is None
                     else torch.cat([self.bank, z[:, None, :]], dim=1))
        if m.slow is not None:
            zrows = (torch.cat(self.tile_x, dim=1)
                     if getattr(m.slow, "rows", False) else None)
            self.read_vec = m.slow.step(
                z, self.mems, self.t // self.tile - 1, zrows=zrows)
        self.tile_sums = None
        self.tile_x = []
        self.tile_n = 0

    def _bank_read(self):
        """The bank the blocks read for this chunk.

        The full bank by default; EngramStepper overrides this to hand the
        blocks a selected slice instead, which is the only seam between the
        two read paths, the block attends whatever bank it is given.
        """
        return self.bank

    @torch.no_grad()
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        """ids (1, k) int64 -> logits (1, k, vocab); k must fit inside the
        open tile (chunk() splits at tile edges, which for band==tile are
        also the band edges)."""
        m = self.m
        T = ids.shape[1]
        if self.t == 0:
            self._ptr_hist = []
        if self.t + T > self.band_end():
            raise ValueError(
                f"{T} bytes from {self.t} cross the band edge at "
                f"{self.band_end()}; call chunk() instead")
        lo = self.visible_from()
        cut = 0 if self.k[0] is None else max(0, lo - self.k0)
        x = m.emb(ids)
        if m.slow is not None:
            rv = self.read_vec
            if rv.dim() == 3 and rv.shape[1] != T:
                rv = rv.mean(1, keepdim=True)   # short tail: pool the read
            elif rv.dim() == 2:
                rv = rv[:, None, :]
            x = x + self.g.get("slow", self.one) * rv
        pos = torch.arange(self.t, self.t + T, device=self.dev)
        if self.tile_sums is None:
            self.tile_sums = [torch.zeros(1, m.d, device=self.dev)
                              for _ in range(self.n_blocks)]
            self.tile_x = []
            self.tile_n = 0
        new = []
        masks = {}
        for li, blk in enumerate(m.blocks):
            if self.k[li] is None or cut >= self.k[li].shape[2]:
                wk = wv = None
            else:
                wk, wv = self.k[li][:, :, cut:], self.v[li][:, :, cut:]
            mask = None
            if wk is not None and wk.shape[2] > blk.window:
                key = (blk.sinks, wk.shape[2])
                mask = masks.get(key)
                if mask is None:
                    mask = masks[key] = self._carry_mask(
                        T, blk.sinks, wk.shape[2], self.dev)
            x, kk, vv = blk(x, pos, wk, wv, bank=self._bank_read(), pool=m.pool,
                            layer=li, mask=mask,
                            g_bank=self.g.get("bank", self.one),
                            g_moe=self.g.get("moe", self.one))
            new.append((kk, vv))
            self.tile_sums[li] = self.tile_sums[li] + x.sum(1)
            if li == self.n_blocks - 1:
                self.tile_x.append(x)
        if self.k[0] is None:
            self.k0 = self.t
        for li, (kk, vv) in enumerate(new):
            if self.k[li] is None:
                self.k[li], self.v[li] = kk, vv
            else:
                self.k[li] = torch.cat([self.k[li], kk], dim=2)
                self.v[li] = torch.cat([self.v[li], vv], dim=2)
        n = self.k[0].shape[2]
        if n > self.keep:
            drop = n - self.keep
            for li in range(len(self.k)):
                self.k[li] = self.k[li][:, :, drop:]
                self.v[li] = self.v[li][:, :, drop:]
            self.k0 += drop
        self.t += T
        self.tile_n += T
        if self.tile_n >= self.tile:
            if self.tile_n != self.tile:
                raise AssertionError("a call crossed a tile edge")
            self._close_tile()
        logits = torch.nn.functional.linear(m.norm(x), m.emb.weight)
        if int(getattr(m, "pointer_head", 0) or 0):
            logits = self._ptr_apply(x, ids, logits)
        return logits

    def _ptr_apply(self, x, ids, logits):
        """The learned pointer head over this stepper's own past.

        Mirrors Rebar6._head_biases: keys are ptr_k(norm(h)) at every past
        position, accumulated across byte calls (detached, like the carry);
        queries attend strictly backwards; the next-byte distribution mixes
        into the logits through the learned gate, returned as log-probs. The
        full forward computes the same quantities from the whole prompt at
        once - the stepper computes them incrementally and the two agree
        position by position (gated in model/kvcache_test.py).
        """
        m = self.m
        F = torch.nn.functional
        hn = m.norm(x)
        q = F.normalize(m.ptr_q(hn), dim=-1)
        k_cur = F.normalize(m.ptr_k(hn), dim=-1)
        hist = self._ptr_hist
        keys = torch.cat([hk for hk, _hi in hist] + [k_cur], dim=1) \
            if hist else k_cur
        past_ids = torch.cat([hi for _hk, hi in hist] + [ids], dim=1) \
            if hist else ids
        off = past_ids.shape[1] - ids.shape[1]
        cand = torch.zeros_like(past_ids)
        cand[:, :-1] = past_ids[:, 1:]
        spos = torch.arange(keys.shape[1], device=ids.device)
        tpos = off + torch.arange(ids.shape[1], device=ids.device)
        scores = m.ptr_temp * torch.matmul(q, keys.transpose(1, 2))
        allowed = spos.view(1, 1, -1) < tpos.view(1, -1, 1)
        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        attn = torch.where(allowed, attn, torch.zeros_like(attn))
        copy_dist = torch.zeros_like(logits)
        copy_dist.scatter_add_(
            2, cand.unsqueeze(1).expand(
                ids.shape[0], ids.shape[1], -1).clamp(min=0), attn)
        g = torch.sigmoid(m.ptr_gate(hn))
        p = g * torch.softmax(logits, dim=-1) + (1.0 - g) * copy_dist
        # Match model/v6.py: copy_dist leaks mass where there is no past
        # (position 0), so renormalize the mixture before taking logs.
        p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        self._ptr_hist = hist + [(k_cur.detach(), ids.detach())]
        return torch.log(p + 1e-9)


class Compiled(Stepper):
    """The arithmetic of Stepper, traced into one graph per call.

    Stepper stays the reference so the comparison is not the compiled path
    checking itself. The buffers are stacked into a single tensor because torch
    traces one argument better than eight.

    Decode only: the graph captures the weights it was traced with, so a
    training step invalidates it. Keep the run width constant, 64 bytes:
    dynamo holds one graph per carried width, and a mixed-size stream spends
    its recompile limit and falls back to eager for the rest of the process.
    """

    def __init__(self, model, window: int = 128, band: int = 64, mode: str = "default",
                 dynamic: bool = True, keep: "int | None" = None):
        super().__init__(model, window, band, keep)
        # The lean assembly, and it says so here rather than answering: with the
        # tile-keyed grafts present this stepper returned logits 12.8 nats away from
        # the full forward - measured on the audit checkpoint, 09/12/26 - instead of
        # raising, which is the one failure mode a fast decode path must not have.
        if (getattr(model, "slow", None) is not None
                or getattr(model, "pool", None) is not None
                or getattr(model, "zp_w", None) is not None
                or getattr(model, "has_bank", False)):
            raise NotImplementedError(
                "the tile-keyed grafts (slow, pool, zp_w, bank) are not carried by this "
                "stepper; use SlowStepper for a checkpoint that has them")
        # The carry is one fixed width, so every call has the same shape and
        # dynamo keeps one graph. window + band bounds what any byte may see:
        # the anchor sits at most band-1 rows back, so the oldest visible key is
        # t - band + 1 - window, which this width covers at every phase.
        self.cw = window + band
        # `keep` as a parameter is None unless the caller pins it, and the
        # super().__init__ above is what turns None into a width. Comparing the
        # parameter raised TypeError on every construction, which is why nothing in
        # this repo instantiates this class and why the 18.4 us/byte its docstring
        # quotes was never measured against the stepper the decoder actually runs.
        if self.keep < self.cw:
            raise ValueError(f"keep {self.keep} cannot hold the {self.cw}-key carry")
        self.sinks = int(model.blocks[0].sinks)
        self._wmask = {}
        self.k = self.v = None           # stacked (layers, 1, heads, keys, dim)
        try:
            self.fn = torch.compile(_step, mode=mode, dynamic=dynamic, fullgraph=False)
        except Exception:
            self.fn = _step

    def window_mask(self, t: int, T: int) -> torch.Tensor:
        """(1,1,T,sinks+cw+T) visibility for the fixed-width carry at position t.

        A byte may see back to its band anchor minus the window, and the carry
        holds the last cw keys, so the keys older than that bound are hidden
        here. Only the phase t % band matters, so there are at most `band`
        masks, built once and reused.
        """
        key = (t % self.band, T)
        m = self._wmask.get(key)
        if m is None:
            dev = self.dev
            carry = torch.arange(t - self.cw, t, device=dev)
            rows = torch.arange(t, t + T, device=dev)
            t_off = (rows // self.tile) * self.tile
            anchor = t_off + self.band * ((rows - t_off) // self.band)
            vis = carry[None, :] >= (anchor - self.window)[:, None]
            idx = torch.arange(T, device=dev)
            causal = idx[None, :] <= idx[:, None]
            sinks = torch.ones(T, self.sinks, dtype=torch.bool, device=dev)
            m = torch.cat([sinks, vis, causal], dim=1)[None, None]
            self._wmask[key] = m
        return m

    @torch.no_grad()
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        if self.t + ids.shape[1] > self.band_end():
            raise ValueError(
                f"{ids.shape[1]} bytes from {self.t} crosses the band edge at "
                f"{self.band_end()}; call chunk() instead")
        T = ids.shape[1]
        # The carried slice is always cw keys and the ones this call may not see
        # are masked, so the traced shapes are constant. Slicing to the visible
        # set instead would hand dynamo a new width every byte, and it spends its
        # recompile limit on the first few bytes and then quietly runs eager for
        # the rest of the stream (report §99).
        #
        # The gate is exact equality with keep, not "at least cw": a buffer
        # between the two gives the slice a different stride, which is a guard
        # dynamo also recompiles on, so the ramp stays eager and there is one
        # shape per batch size after it.
        steady = self.k is not None and self.k.shape[3] == self.keep
        fn, kb, vb, mask = _step, None, None, None
        if steady:
            fn = self.fn
            kb, vb = self.k[:, :, :, -self.cw:], self.v[:, :, :, -self.cw:]
            mask = self.window_mask(self.t, T)
        elif self.k is not None:
            cut = max(0, self.visible_from() - self.k0)
            if cut < self.k.shape[3]:
                kb, vb = self.k[:, :, :, cut:], self.v[:, :, :, cut:]
        pos = torch.arange(self.t, self.t + T, device=self.dev)
        logits, nk, nv = fn(ids, kb, vb, pos, self.m, mask)
        self._carry(nk, nv)
        self.t += T
        return logits

    def _carry(self, nk: torch.Tensor, nv: torch.Tensor) -> None:
        if self.k is None:
            self.k, self.v, self.k0 = nk, nv, self.t
        else:
            self.k = torch.cat([self.k, nk], dim=3)
            self.v = torch.cat([self.v, nv], dim=3)
        drop = max(0, self.k.shape[3] - self.keep)
        if drop:
            self.k = self.k[:, :, :, drop:].contiguous()
            self.v = self.v[:, :, :, drop:].contiguous()
            self.k0 += drop


class EngramStepper(SlowStepper):
    """SlowStepper whose bank read is selected by an 8-gram index.

    The baseline hands the blocks the whole bank, so the exact layers run an
    O(tiles) softmax per byte once the context grows. Here each chunk's
    8-grams query a fixed-slot table (the PersistentIndex, positions only)
    for the tiles that share its content, and the blocks receive those bank
    entries plus a recency tail: O(topk) reads at any context length. The
    block arithmetic is unchanged: it attends the bank it is given, and
    while the bank is no larger than recency+8 the slice IS the bank, so
    the logits equal the baseline exactly; the needle harness checks this.

    Admission "all" stores every window (latest-wins, the store-everything
    density); "first" stores a gram only when the table does not already
    hold it (bounded on repetitive text); "needle" stores only windows with
    a digit or an uppercase byte (the measured needle density).
    """

    def __init__(self, model, window=128, band=64, keep=None, table_bits=20,
                 topk=64, recency=16, admission="all", gram=8):
        super().__init__(model, window, band, keep)
        if admission not in ("all", "first", "needle"):
            raise ValueError(f"unknown admission {admission!r}")
        from v6 import PersistentIndex   # local import keeps kvcache light
        self.gidx = PersistentIndex(table_bits=table_bits, d=1, device="cpu",
                                    ways=1)
        self.topk, self.recency = int(topk), int(recency)
        self.admission, self.gram = admission, int(gram)
        self.hist = []          # the last tile + gram - 1 ids
        self._slice = None      # bank slice for the chunk being processed
        self.stores = 0
        self.slice_n = 0        # tiles in the most recent bank slice

    def _windows(self, vals):
        """(keys, windows) of every gram-wide window in vals."""
        w, keys, wins = self.gram, [], []
        for i in range(len(vals) - w + 1):
            win = vals[i:i + w]
            g = 0
            for v in win:
                g = g * 257 + v          # base 257: EOT (256) is safe
            # 257**8 exceeds int64; mask to 63 bits so keys fit the
            # index's long storage. Collisions only add candidate
            # tiles to an approximate retrieval slice - harmless.
            keys.append(g & ((1 << 63) - 1))
            wins.append(win)
        return keys, wins

    def _admit(self, keys, wins):
        if self.admission == "all":
            return keys
        if self.admission == "needle":
            return [k for k, w in zip(keys, wins)
                    if any(48 <= c <= 57 or 65 <= c <= 90 for c in w)]
        t = torch.tensor(keys, dtype=torch.long)
        idx = t % self.gidx.size
        held = (self.gidx.seen[idx].squeeze(-1) > 0) & (self.gidx.fp[idx] == t)
        return [k for k, h in zip(keys, held.tolist()) if not h]

    def _close_tile(self):
        super()._close_tile()
        if self.bank is None:
            return
        tile_idx = self.bank.shape[1] - 1
        keys, wins = self._windows(self.hist[-(self.tile + self.gram - 1):])
        keys = self._admit(keys, wins)
        if not keys:
            return
        t = torch.tensor(keys, dtype=torch.long)
        self.gidx.store(t, torch.zeros(len(keys), 1),
                        positions=torch.full((len(keys),), tile_idx,
                                            dtype=torch.long))
        self.stores += len(keys)

    def _select(self):
        """The bank slice the blocks read for the chunk about to run."""
        b = self.bank
        if b is None or b.shape[1] <= self.recency + 8:
            self.slice_n = 0 if b is None else int(b.shape[1])
            return b
        keys, _ = self._windows(self.hist)
        n = b.shape[1]
        rec = torch.arange(max(0, n - self.recency), n)
        if not keys:
            self.slice_n = int(rec.numel())
            return b[:, rec, :]
        t = torch.tensor(keys, dtype=torch.long)
        idx = t % self.gidx.size
        hit = (self.gidx.seen[idx].squeeze(-1) > 0) & (self.gidx.fp[idx] == t)
        pos = self.gidx.pos[idx][hit]
        pos = pos[(pos >= 0) & (pos < n)]
        sel = torch.unique(torch.cat([pos, rec])) if pos.numel() else rec
        cap = self.topk + self.recency
        if sel.numel() > cap:            # keep the most recent tiles
            sel, _ = torch.sort(sel)
            sel = sel[-cap:]
        sel, _ = torch.sort(sel)
        self.slice_n = int(sel.numel())
        return b[:, sel, :]

    def _bank_read(self):
        return self._slice if self._slice is not None else self.bank

    @torch.no_grad()
    def byte(self, ids: torch.Tensor) -> torch.Tensor:
        self.hist.extend(ids[0].tolist())
        self._slice = self._select()
        r = super().byte(ids)
        keep_n = self.tile + self.gram - 1
        if len(self.hist) > keep_n:
            del self.hist[:-keep_n]
        return r
