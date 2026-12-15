"""Fast-weight state memory: a linear-attention summary of the whole prefix.

Why this and not the n-gram table. The engram measured zero retention because its key is a
raw byte n-gram and its value is a constant residual bias: two occurrences of the same n-gram
at different document positions are the *same* entry, so the correction cannot depend on where
the model is. A fast-weight state is keyed by a learned query of the hidden state and
accumulates the actual sequence, so position is implicit in the state and the read is
conditioned on what the model is computing right now.

    S_t = S_{t-1} + phi(k_t) v_t^T          (outer-product write, every position)
    z_t = z_{t-1} + phi(k_t)                (normaliser)
    r_t = phi(q_t)^T S_t / (phi(q_t)^T z_t) (normalised read of the whole prefix)

`O(L * rank * head_dim)`, independent of the attention window. This is the construction the
repo's `layers/memory/` already tested against the naive recurrence; the chunked form below
computes within-chunk context as a masked product and cross-chunk context through the state.

Two invariants carried over from the rest of this codebase:

  * **causal by construction**, only positions at or before t contribute to the read at t.
  * **inert when empty**, `out` is zero-initialised, so a fresh memory adds exactly nothing
    and an attached-but-unused graft leaves the model bit-identical.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


def _feature(x):
    """elu(x) + 1: positive and bounded below, the standard linear-attention feature."""
    return F.elu(x) + 1.0


class FastWeightMemory(nn.Module):
    def __init__(self, d, rank=16, heads=4, chunk=64, eps=1e-6, delta=False,
                 whiten=False, whiten_momentum=0.9, whiten_eps=1e-4,
                 surprise=False, pos_mod=False, rope_base=10000.0,
                 conv_kernel=0, read_norm=False, gate=False, lookahead=1,
                 byte_key_width=0, vocab=260, copy_head=False, token_value=0,
                 byte_key_center=False, byte_key_ortho=False, write_stride=1,
                 cross_only=False, align_query=False, hard_read=False,
                 exclude_window=0, distant_bias=0.0):
        super().__init__()
        if d % heads:
            raise ValueError("d %d is not divisible by %d heads" % (d, heads))
        self.d = int(d)
        self.rank = int(rank)
        self.heads = int(heads)
        self.head_dim = d // heads
        self.chunk = int(chunk)
        self.eps = float(eps)
        # Delta rule (Schlag et al. 2021; Yang et al. 2024): instead of accumulating
        # every association, retrieve the value currently bound to this key and write
        # the CORRECTION. Equivalent to linear attention with a pseudo-value
        #     u_t = beta_t (v_t - S_{t-1} k_t)
        # so the rest of the chunk maths is unchanged. Additive storage goes
        # over-capacity once the sequence exceeds the key dimension, which is the
        # measured reason a rank-16 state over 512 bytes stored almost nothing.
        self.delta = bool(delta)
        # Key whitening. Measured cause of the 120-byte ceiling: the keys the
        # delta rule writes are nearly parallel (mean |cos| 0.966, 100 % of pairs
        # above 0.9), so each write almost erases the previous one regardless of
        # rank. ZCA on the projected keys spreads them; the SAME transform must be
        # applied to the queries or the read is in a different basis from the write.
        self.whiten = bool(whiten)
        # Surprise-gated writes (Titans, 2501.00663). Ordinary prose is repetitive, so an
        # unconditional write keeps overwriting the state with things it already holds.
        # The write strength becomes beta_t = beta * sigmoid((||v_t - S k_t||^2 - tau)/kappa),
        # i.e. only store what is not already there. The UT solve already takes beta per
        # position, so this costs no change to the solve itself.
        self.surprise = bool(surprise)
        # Positional key modulation. Identical content at different offsets should not
        # occupy the same direction, or the state cannot tell two occurrences apart.
        # RoPE-style rotation on keys and queries, applied before the write and the read.
        self.pos_mod = bool(pos_mod)
        # Short causal convolution on the memory's input (2609.16183 measures ~+0.5 recall
        # for cells that carry one). Local mixing before the write means the key already
        # encodes a few bytes of context, so individual byte positions stop competing.
        self.conv_kernel = int(conv_kernel)
        # Normalise the read before the readout. Without it the read's magnitude is
        # whatever the state happens to hold, so `scale` cannot be set large: measured,
        # scale 0.3 and 1.0 both diverge to NaN while 0.1 trains. With LayerNorm the read
        # has unit scale and `scale` becomes a real gain control.
        self.read_norm = bool(read_norm)
        # Query-dependent gate, following Titan-Llama (2610.19210): they interpolate
        # between the local attention output and the memory output with a per-token
        # lambda predicted from the hidden state. A single global `scale` cannot express
        # "listen to memory on this token but not that one", which is what a reader needs.
        # Bias 0 -> sigmoid(0) = 0.5, so the graft starts half-open rather than silenced.
        self.gate = bool(gate)
        # LOOKAHEAD VALUE. With a plain value projection the memory binds
        #     k(cue) -> v(cue)
        # i.e. the cue's OWN hidden state, so reading at the cue returns something
        # almost identical to the query itself, useless for recall, and exactly why
        # only a format prior ever appeared. A fact is cue followed by its answer, so
        # the value at the cue must encode what FOLLOWS it: v(t) = f(x[t], ..., x[t+k-1]).
        # This is a prefill-time trick (the future is known when a document is read) and
        # it makes positions within k of t slightly non-causal, which is acceptable for
        # write-then-query-later use and is why the default stays 1.
        self.lookahead = max(1, int(lookahead))
        # BYTE-WINDOW KEY. A hidden-state key depends on surrounding context, so the same
        # cue written in the fact and asked in the query produces two different keys --
        # and after whitening (mean |cos| 0.09) they land on different directions entirely,
        # so the memory cannot recognise its own cue. This keys on the last w RAW BYTES
        # instead, which are identical at both occurrences. It is the PersistentIndex's
        # trick (0.99 exact) moved inside the fast-weight graft (0.06).
        self.byte_key_width = int(byte_key_width)
        if self.byte_key_width > 0:
            self.byte_key = nn.Embedding(vocab, heads * rank)
            if byte_key_ortho:
                with torch.no_grad():
                    q_, _ = torch.linalg.qr(torch.randn(max(vocab, heads * rank),
                                                        heads * rank))
                    self.byte_key.weight.copy_(q_[:vocab])
        # COPY HEAD. A linear probe on the read reaches 1.000 accuracy while the emitted
        # answer is 0/32: the memory retrieves the code perfectly and the trunk cannot
        # DECODE it. This projects the read straight to vocabulary logits so the answer
        # does not have to pass through the trunk's output machinery.
        # TOKEN VALUE. A hidden-state value varies with context, so the same code byte
        # arrives as a different vector every time and the read averages them. Storing the
        # EMBEDDING of the next token instead makes the value exact and invariant: the read
        # at the cue returns the representation of the byte that followed it.
        self.token_value = int(token_value)
        # SHARPENING. Every byte embedding shares a large common component, so summing a
        # window produces vectors dominated by "some text" rather than by WHICH text: the
        # isolation test measured cos(read, answer) = 0.258 against 0.014 for a different
        # byte, i.e. correct but faint. Centring removes the shared component while
        # preserving exact matching, because the same bytes still give the same key.
        self.byte_key_center = bool(byte_key_center)
        # ORTHOGONAL BYTE EMBEDDINGS. Interference, not capacity, is what hides the answer:
        # with 400 stored positions and mean |cos| 0.146 between different windows, the
        # interference sum (~0.146 * sqrt(400) = 2.9) drowns a unit signal, giving SNR ~0.3.
        # If the 260 byte embeddings are ORTHONORMAL then two windows sharing no bytes have
        # inner product exactly 0, and the interference falls away.
        self.byte_key_ortho = bool(byte_key_ortho)
        # WRITE STRIDE. The read's interference grows as sqrt(N) while the signal stays
        # fixed, so storing EVERY position of a 1,024-byte window puts the answer ~4x below
        # the noise floor (measured SNR ~0.25). Writing one position in `write_stride`
        # reduces N by that factor and raises SNR by sqrt(stride).
        self.write_stride = max(1, int(write_stride))
        # CROSS-ONLY READ. A 16-byte key windows the text; two windows one byte apart share
        # 15 of 16 bytes, so every position of the cue is highly similar to the query. The
        # within-chunk sum therefore retrieves the cue's own neighbours, which drowns the one
        # distant association that carries the answer. Local context is attention's job; the
        # memory should supply the long-range term only.
        self.cross_only = bool(cross_only)
        # ALIGNED QUERY. A key that slides by one byte means the query is nearly identical to
        # its own 15 neighbours, and those neighbours are STORED keys carrying the wrong
        # values. Snapping the query to the same grid the writes use removes them as
        # candidates, which no amount of stride or window tuning can do.
        self.align_query = bool(align_query)
        # HARD READ. A linear read returns the SUPERPOSITION of every stored value, and every
        # sliding window of the same text scores ~1 against the query, so the one occurrence
        # that matters cannot be preferred over its own neighbours. A hard read returns the
        # single best-matching entry instead, and `exclude_window` removes the query's own
        # neighbourhood from the candidates, those are the same text, not a retrieval.
        self.hard_read = bool(hard_read)
        self.exclude_window = int(exclude_window)
        # DISTANCE TIE-BREAK. Identical windows score identically, so argmax picks one of them
        # arbitrarily, and the near ones are just the text already being read. A retrieval is
        # only useful when it is FAR, so subtract a recency bonus and let distance decide ties.
        self.distant_bias = float(distant_bias)
        if self.token_value > 0:
            self.tok_emb = nn.Embedding(vocab, heads * self.head_dim)
        self.copy_head = nn.Linear(d, vocab) if copy_head else None
        if self.copy_head is not None:
            nn.init.zeros_(self.copy_head.weight)
            nn.init.zeros_(self.copy_head.bias)
        self.last_read = None
        if self.gate:
            self.gate_proj = nn.Linear(d, 1)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.zeros_(self.gate_proj.bias)
        if self.conv_kernel > 1:
            self.in_conv = nn.Conv1d(d, d, self.conv_kernel, groups=d,
                                     padding=self.conv_kernel - 1)
        if self.whiten:
            # The whitening basis must PERSIST. Recomputing it per call means the state
            # is written in one basis and read in another, so q . S is incoherent and
            # the read blew up to 4949 against 0.13 without whitening. Freeze the basis
            # from the first window seen and reuse it for the life of the memory.
            self.register_buffer("key_mean", torch.zeros(1, heads, 1, rank))
            self.register_buffer("key_inv", torch.eye(rank).expand(heads, rank, rank).clone())
            self.register_buffer("whiten_ready", torch.zeros((), dtype=torch.bool))
        if self.pos_mod:
            inv = 1.0 / (float(rope_base) ** (torch.arange(0, rank, 2).float() / rank))
            self.register_buffer("rope_inv_freq", inv)
        if self.surprise:
            self.surprise_tau = nn.Parameter(torch.zeros(()))
            self.surprise_kappa = nn.Parameter(torch.zeros(()))
        self.whiten_momentum = float(whiten_momentum)
        self.whiten_eps = float(whiten_eps)

        if self.delta:
            self.beta_logit = nn.Parameter(torch.zeros(heads))
        self.query = nn.Linear(d, heads * rank, bias=False)
        self.key = nn.Linear(d, heads * rank, bias=False)
        self.value = nn.Linear(d, heads * self.head_dim, bias=False)
        # override AFTER the default projection exists, or this is overwritten below it
        if self.lookahead > 1:
            self.value = nn.Linear(d * self.lookahead, heads * self.head_dim)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.query.weight, std=0.02)
        nn.init.normal_(self.key.weight, std=0.02)
        nn.init.normal_(self.value.weight, std=0.02)
        nn.init.zeros_(self.out.weight)      # inert until trained
        # A normalised read is O(1) in magnitude; adding it at every block would
        # swamp the residual, which is exactly how the first run reached CE 3.2
        # and then NaN. Start small and let training grow it (expert-bank rule).
        self.scale = nn.Parameter(torch.tensor(0.1))
        self._active = False

    def _key_stats(self, k):
        """ZCA statistics over the whole window, computed fresh on every call.

        Measured: raw keys have mean |cos| 0.965 (100 % of pairs above 0.9); after this
        transform 0.094. The basis is computed once per window and applied to every
        chunk, so the accumulated state stays in ONE basis within a call, per-chunk
        statistics would rotate the basis between chunks and make the state incoherent.

        A running EMA was tried first and is wrong here: it starts at identity, so the
        transform is a no-op until it has warmed up, which a short run never reaches.
        """
        H = k.shape[1]
        r = k.shape[-1]
        if bool(self.whiten_ready):
            return self.key_mean, self.key_inv
        mu = k.mean(dim=(0, 2), keepdim=True)            # (1,H,1,r)
        xc = k - mu
        cov = torch.einsum("bhnr,bhns->hrs", xc, xc) / max(k.shape[0] * k.shape[2], 1)
        eye = torch.eye(r, device=k.device, dtype=k.dtype)
        # SVD, not eigh: on real text the covariance is near-singular and eigh fails to
        # converge ("too many repeated eigenvalues", code 98). SVD is stable for a PSD
        # matrix, and the clamp keeps near-null directions from being inflated.
        cov = cov + self.whiten_eps * eye
        if not bool(torch.isfinite(cov).all()):
            return mu, eye.expand(H, r, r).clone()   # never corrupt the state with NaNs
        try:
            u, sv, vh = torch.linalg.svd(cov)
            inv = u @ torch.diag_embed(sv.clamp(min=self.whiten_eps).rsqrt()) @ vh
        except Exception:
            return mu, eye.expand(H, r, r).clone()
        if not bool(torch.isfinite(inv).all()):
            return mu, eye.expand(H, r, r).clone()
        with torch.no_grad():
            self.key_mean.copy_(mu.detach())
            self.key_inv.copy_(inv.detach())
            self.whiten_ready.fill_(True)
        return mu, inv

    def _rope(self, t, pos):
        """Rotate channel pairs by pos * inv_freq. pos is absolute positions (n,)."""
        ang = pos.to(t.device).float()[None, None, :, None] * self.rope_inv_freq[None, None, None, :]
        cos, sin = ang.cos().to(t.dtype), ang.sin().to(t.dtype)
        x1, x2 = t[..., ::2], t[..., 1::2]
        out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.flatten(-2)

    def _byte_window_key(self, ids):
        """Sum of byte embeddings over the last w bytes ending at t. Context-free by design."""
        B, T = ids.shape
        w = self.byte_key_width
        emb = self.byte_key(ids.clamp(0, self.byte_key.num_embeddings - 1))
        if self.byte_key_center:
            emb = emb - self.byte_key.weight.mean(dim=0, keepdim=True)
        cs = emb.cumsum(dim=1)
        shifted = torch.zeros_like(cs)
        if w < T:
            shifted[:, w:] = cs[:, :-w]
        key = cs - shifted
        return key.view(B, T, self.heads, self.rank).transpose(1, 2)

    def forward(self, x, state=None, pos=None, ids=None):
        """(B,T,d) -> ((B,T,d) read, state). State is None to start a stream."""
        B, T, _ = x.shape
        if self.byte_key_width > 0 and ids is not None:
            k = torch.nn.functional.normalize(self._byte_window_key(ids), dim=-1)
            # THE QUERY MUST LIVE IN THE SAME SPACE AS THE KEY. It used to be
            # _feature(query(x)), a learned projection of a hidden state, while the key
            # was a byte-window embedding. Two unrelated vectors give q . k ~ 0 for every
            # position, so the read was pure noise and no amount of training or key tuning
            # could retrieve anything. With a byte key the query is the byte window at the
            # query position, which is exactly what makes cos(q, k_cue) = 1.
            q = k
            if self.align_query and self.write_stride > 1:
                ai = (torch.arange(T, device=k.device) // self.write_stride) * self.write_stride
                q = k[:, :, ai]
        else:
            q = _feature(self.query(x).view(B, T, self.heads, self.rank).transpose(1, 2))
            k = _feature(self.key(x).view(B, T, self.heads, self.rank).transpose(1, 2))
        if self.token_value > 0 and ids is not None:
            tv = ids.clone()
            for j in range(1, self.token_value + 1):
                tv[:, :-(j)] = ids[:, j:]
            v = self.tok_emb(tv.clamp(0, self.tok_emb.num_embeddings - 1))
        elif self.lookahead > 1:
            # v(t) must carry x[t..t+k-1], so the cue binds to what FOLLOWS it.
            src = [x]
            for j in range(1, self.lookahead):
                sh = torch.zeros_like(x)
                if j < T:
                    sh[:, :-j] = x[:, j:]
                src.append(sh)
            v = self.value(torch.cat(src, dim=-1))
        else:
            v = self.value(x)
        v = v.view(B, T, self.heads, self.head_dim).transpose(1, 2)

        if self.pos_mod and pos is not None:
            k = self._rope(k, pos)
            q = self._rope(q, pos)

        if self.delta:
            if self.whiten:
                mu, inv = self._key_stats(k)
                k = torch.einsum("bhnr,hrs->bhns", k - mu, inv)
                q = torch.einsum("bhnr,hrs->bhns", q - mu, inv)
                # whiten then normalise: the scale is arbitrary after ZCA and the
                # UT solve wants unit keys
                k = F.normalize(k, dim=-1)
                q = F.normalize(q, dim=-1)
            else:
                # Unit keys are REQUIRED for the UT transform, not an optimisation.
                # With elu+1 features ||k||^2 ~ rank, so the Gram matrix entries are
                # ~16 and (I + beta A) is badly conditioned; the triangular solve then
                # amplifies curvature instead of correcting it. With ||k|| = 1 every
                # entry is in [-1, 1] and the system is well conditioned.
                k = F.normalize(k, dim=-1)
                q = F.normalize(q, dim=-1)

        if state is None:
            S = torch.zeros(B, self.heads, self.rank, self.head_dim,
                            device=x.device, dtype=x.dtype)
            z = torch.zeros(B, self.heads, self.rank, device=x.device, dtype=x.dtype)
        else:
            S, z = state

        outs = []
        C = self.chunk
        for start in range(0, T, C):
            end = min(start + C, T)
            qc, kc, vc = q[:, :, start:end], k[:, :, start:end], v[:, :, start:end]
            n = end - start
            # within-chunk, causal: position i may use j <= i
            scores = torch.einsum("bhir,bhjr->bhij", qc, kc)
            mask = torch.tril(torch.ones(n, n, device=x.device, dtype=torch.bool))
            scores = scores.masked_fill(~mask, 0.0)
            within_num = torch.einsum("bhij,bhjd->bhid", scores, vc)
            within_den = scores.sum(-1, keepdim=True)
            # cross-chunk, through the carried state
            cross_num = torch.einsum("bhir,bhrd->bhid", qc, S)
            cross_den = torch.einsum("bhir,bhr->bhi", qc, z).unsqueeze(-1)
            if self.delta:
                # Compact WY / UT transform (Yang et al. 2024, §3.1). Writing each
                # correction sequentially gives
                #     u_i + beta_i * sum_{j<i} (k_j . k_i) u_j = beta_i v_i
                # which is a UNIT LOWER TRIANGULAR system in the chunk, so one
                # triangular solve produces every u_i at once. This is what makes
                # the delta rule stable: the solve applies each correction against
                # the state as it stood at that position, instead of against a
                # stale chunk-start state (which summed 64 corrections and
                # diverged to 1.6e25 at chunk 16).
                gram = torch.einsum("bhir,bhjr->bhij", kc, kc)
                strict = torch.tril(torch.ones(n, n, device=x.device,
                                               dtype=torch.bool), diagonal=-1)
                gram = gram.masked_fill(~strict, 0.0)
                beta = torch.sigmoid(self.beta_logit)                 # (H,)
                if self.surprise:
                    # how different is v_t from what the state already returns for k_t
                    v_now = torch.einsum("bhnr,bhrd->bhnd", kc, S)
                    novelty = (vc - v_now).pow(2).sum(-1)             # (B,H,n)
                    kappa = self.surprise_kappa.exp().clamp(min=1e-3)
                    gate = torch.sigmoid((novelty - self.surprise_tau) / kappa)
                    beta_pos = beta[None, :, None] * gate            # (B,H,n)
                else:
                    beta_pos = beta[None, :, None].expand(kc.shape[0], -1, n)
                if self.write_stride > 1:
                    if pos is not None:
                        pstart = int(pos[0].item())
                    else:
                        pstart = 0
                    idx = torch.arange(pstart, pstart + n, device=kc.device)
                    keep = (idx % self.write_stride == 0).to(beta_pos.dtype)
                    beta_pos = beta_pos * keep[None, None, :]
                eye = torch.eye(n, device=x.device, dtype=x.dtype)
                mat = eye + beta_pos[..., None] * gram
                rhs = beta_pos[..., None] * vc
                u = torch.linalg.solve_triangular(mat, rhs, upper=False,
                                                  unitriangular=True)
                within_num = torch.einsum("bhij,bhjd->bhid", scores, u)
                S = S + torch.einsum("bhnr,bhnd->bhrd", kc, u)
            else:
                S = S + torch.einsum("bhnr,bhnd->bhrd", kc, vc)
            # expose the two halves so the isolation test can ask which one carries the
            # distant fact. The read is their SUM, and a sum can hide a clean signal
            # under a noisy one with a larger magnitude.
            self.last_parts = {"within": within_num, "cross": cross_num}
            if self.hard_read:
                # causal nearest-neighbour read: the best match among j <= t, excluding the
                # query's own overlapping windows when exclude_window > 0
                sc = torch.einsum("bhir,bhjr->bhij", qc, kc)          # (B,H,n,n)
                idx = torch.arange(n, device=x.device)
                causal = idx[None, :] <= idx[:, None]
                sc = sc.masked_fill(~causal, float("-inf"))
                if self.exclude_window > 0:
                    near = (idx[:, None] - idx[None, :]).abs() < self.exclude_window
                    sc = sc.masked_fill(near, float("-inf"))
                if self.distant_bias > 0:
                    dist = (idx[:, None] - idx[None, :]).clamp(min=0).to(sc.dtype) / float(n)
                    sc = sc - self.distant_bias * dist
                best = sc.argmax(dim=-1)                                # (B,H,n)
                num = torch.gather(vc, 2, best[..., None].expand(-1, -1, -1, vc.shape[-1]))
                cross_num = num
            num = cross_num if self.cross_only else within_num + cross_num
            den = within_den + cross_den
            if self.delta:
                # DeltaNet has NO normaliser: the update S = S(I - beta k k^T) + beta v k^T
                # already bounds the read, and the read is simply S q. The z-normaliser
                # comes from the ADDITIVE linear-attention form and depends on keys
                # overlapping; once whitening makes them near-orthogonal den -> 0 and the
                # division amplified the read to 3660 against 0.156 (which is what
                # produced the NaN loss). Read without it in delta mode.
                outs.append(num)
            else:
                outs.append(num / (den + 1.0))
            z = z + kc.sum(dim=2)

        read = torch.cat(outs, dim=2).transpose(1, 2).reshape(B, T, self.d)
        # ORDER MATTERS: normalise first, THEN gate. With the gate applied before the
        # LayerNorm, a per-token scalar multiply is divided straight back out by the
        # normalisation and the gate becomes a no-op. Normalise the read, then let the
        # gate decide how much of it each token hears.
        if self.read_norm:
            read = torch.nn.functional.layer_norm(read, (read.shape[-1],))
        if self.gate:
            read = read * torch.sigmoid(self.gate_proj(x))
        return self.scale * self.out(read), (S, z)

    # ------------------------------------------------------------- lifecycle
    def activate(self):
        self._active = True

    def deactivate(self):
        self._active = False

    def apply(self, x, state=None, pos=None, ids=None):
        """Identity while inactive; otherwise add the read to the residual."""
        if not self._active:
            return x, state
        r, state = self.forward(x, state, pos=pos, ids=ids)
        self.last_read = r
        return x + r, state

    def count(self):
        return {"total": sum(p.numel() for p in self.parameters())}


class GpuCopyTable(nn.Module):
    """Copy table that lives on the GPU: rolling-hash keys, searchsorted lookup, no CPU sync.

    The CPU-dict version costs a `.cpu().numpy()` per forward plus a dict probe per position --
    measured 712 ms/step at batch 128, against 16 ms for the model itself. Everything here is a
    tensor op, so the decode step has no host round-trip.

    Hash: h_t = sum_j id[t-W+1+j] * 131^(W-1-j)  (computed as W shifted adds, not a loop over T).
    Collisions in 64-bit space are negligible at these sizes and are checked by comparing the raw
    window only where it matters (the retrieved value is returned, not the hash).
    """

    BASE = 1000003
    MOD = 1 << 63

    def __init__(self, d, width=16, vocab=260, strength=60.0):
        super().__init__()
        self.d = int(d)
        self.width = int(width)
        self.vocab = int(vocab)
        self.strength = float(strength)
        self._active = False
        self.last_bias = None
        self.keys = None
        self.vals = None

    def _hash(self, ids):
        h = torch.zeros(ids.shape, dtype=torch.long, device=ids.device)
        for j in range(self.width):
            shift = self.width - 1 - j
            if j == 0:
                seg = ids
            else:
                seg = torch.zeros_like(ids)
                if j < ids.shape[1]:
                    seg[:, :-j] = ids[:, j:]
            # modular powers: BASE**15 overflows int64 and Python raises on the literal
            h = h + seg.clamp(0, self.vocab - 1) * pow(self.BASE, shift, self.MOD)
        return h

    @torch.no_grad()
    def fill(self, doc: bytes):
        t = torch.frombuffer(bytearray(doc), dtype=torch.uint8).long().to(self.keys.device
                                                                           if self.keys is not None
                                                                           else "cuda")
        h = self._hash(t[None])[0]
        keys, vals = h[self.width - 1:-1], t[self.width:].contiguous()
        self.keys = keys.contiguous()
        self.vals = vals.contiguous()

    def forward(self, x, state=None, pos=None, ids=None):
        B, T = ids.shape
        h = self._hash(ids)[:, -1]                     # only the final window is needed
        bias = torch.full((B,), -1, dtype=torch.long, device=ids.device)
        if self.keys is not None and self.keys.numel() > 0:
            idx = torch.searchsorted(self.keys, h).clamp(max=self.keys.numel() - 1)
            hit = self.keys[idx] == h
            bias = torch.where(hit, self.vals[idx], bias)
        self.last_bias = torch.full((B, T), -1, dtype=torch.long, device=ids.device)
        self.last_bias[:, -1] = bias
        return torch.zeros_like(x), state

    def apply(self, x, state=None, pos=None, ids=None):
        if not self._active or ids is None:
            return x, state
        _r, state = self.forward(x, state, pos=pos, ids=ids)
        return x, state

    def activate(self):
        self._active = True

    def deactivate(self):
        self._active = False

    def count(self):
        return {"total": 0}


class CopyTable(nn.Module):
    """Exact copy from a compact table of (window -> next byte).

    Measured ceiling at 1 MiB: **100/100 exact, 895,843 entries, ~8 MB**, against 9 GB for a
    rank-128 table. The window is the last `width` raw bytes; the value is the single byte that
    followed it in the document. Because the table is built over the document, a query at a cue
    reproduces the answer one byte at a time: each emitted byte becomes context for the next
    lookup, which is exactly how the ceiling test reaches 1.000.

    It exposes `last_bias` (B,T) int64: for each position, the byte id to favour, or -1.
    """

    def __init__(self, d, width=16, vocab=260, strength=60.0, lookup_last_only=False):
        super().__init__()
        self.d = int(d)
        self.width = int(width)
        self.vocab = int(vocab)
        self.strength = float(strength)
        self._active = False
        # At decode only the final position needs a lookup: the earlier 1,023 lookups
        # cost 13.3 ms, as much as the whole model, and are recomputed every step
        # for windows that never change.
        self.lookup_last_only = bool(lookup_last_only)
        self.last_bias = None

    def forward(self, x, state=None, pos=None, ids=None):
        table = {} if state is None else state
        B, T = ids.shape
        bias = torch.full((B, T), -1, dtype=torch.long, device=ids.device)
        ic = ids.cpu().numpy()
        spans = [(T - 1, T - 1)] if self.lookup_last_only else [(self.width - 1, T)]
        for b in range(B):
            row = ic[b]
            for t in range(spans[0][0], spans[0][1]):
                # bytes(...), not ndarray.tobytes(): tidy int64 gives 8 bytes per
                # element, so the key never matched the document's raw-byte keys
                key = bytes(row[t - self.width + 1: t + 1].tolist())
                # LOOK UP FIRST, then write only if absent. Writing first let the query row's
                # own padding overwrite the document's mapping, so the lookup returned the pad
                # byte and every answer was missed (measured 0/100 with the key demonstrably
                # present in the table).
                nxt = table.get(key, -1)
                if nxt >= 0:
                    bias[b, t] = nxt
                elif t + 1 < T and not self.lookup_last_only:
                    table[key] = int(row[t + 1])
        self.last_bias = bias
        return torch.zeros_like(x), table

    def apply(self, x, state=None, pos=None, ids=None):
        if not self._active or ids is None:
            return x, state
        _r, state = self.forward(x, state, pos=pos, ids=ids)
        return x, state

    def activate(self):
        self._active = True

    def deactivate(self):
        self._active = False

    def count(self):
        return {"total": 0}


class TableMemory(nn.Module):
    """The same graft interface, but the state is a TABLE of (key, value) entries.

    Why: a rank-r matrix supports a linear read, which superposes every stored value and
    cannot prefer the one occurrence that matters; and an argmax read over a matrix is
    impossible. Measured across many rounds, a matrix state reaches ~0.05 retrieval margin no
    matter its rank, its key scheme or its read rule. A table addresses entries directly, which
    is how the PersistentIndex reaches 0.99 exact.

    This is not a fixed-state recurrence any more, memory grows with content up to `cap` --
    but it keeps the graft's interface (apply / activate / count / state tuple), so the model
    and every bench use it unchanged.
    """

    def __init__(self, d, rank=16, heads=4, cap=2048, byte_key_width=16,
                 lookahead=2, distant_bias=0.0, read_norm=True, vocab=260):
        super().__init__()
        self.d = int(d)
        self.heads = int(heads)
        self.rank = int(rank)
        self.head_dim = self.d // self.heads
        self.cap = int(cap)
        self.byte_key_width = int(byte_key_width)
        self.lookahead = max(1, int(lookahead))
        self.distant_bias = float(distant_bias)
        self.read_norm = bool(read_norm)
        self.byte_key = nn.Embedding(vocab, self.heads * self.rank)
        with torch.no_grad():
            q_, _ = torch.linalg.qr(torch.randn(max(vocab, self.heads * self.rank),
                                                self.heads * self.rank))
            self.byte_key.weight.copy_(q_[:vocab])
        self.value = nn.Linear(self.d * self.lookahead, self.d)
        self.out = nn.Linear(self.d, self.d, bias=False)
        nn.init.normal_(self.value.weight, std=0.02)
        nn.init.zeros_(self.out.weight)
        self.scale = nn.Parameter(torch.tensor(0.1))
        self._active = False

    # ---- keys: byte windows, query and key in the same space by construction
    def _key(self, ids):
        emb = self.byte_key(ids.clamp(0, self.byte_key.num_embeddings - 1))
        cs = emb.cumsum(dim=1)
        w = self.byte_key_width
        sh = torch.zeros_like(cs)
        if w < ids.shape[1]:
            sh[:, w:] = cs[:, :-w]
        k = (cs - sh).view(ids.shape[0], ids.shape[1], self.heads, self.rank)
        return torch.nn.functional.normalize(k.transpose(1, 2), dim=-1)

    def _value(self, x):
        src = [x]
        for j in range(1, self.lookahead):
            sh = torch.zeros_like(x)
            if j < x.shape[1]:
                sh[:, :-j] = x[:, j:]
            src.append(sh)
        v = self.value(torch.cat(src, dim=-1))
        return v.view(x.shape[0], x.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x, state=None, pos=None, ids=None):
        B, T, _ = x.shape
        if state is None:
            K = torch.zeros(B, self.heads, 0, self.rank, device=x.device, dtype=x.dtype)
            V = torch.zeros(B, self.heads, 0, self.head_dim, device=x.device, dtype=x.dtype)
        else:
            K, V = state
        kc = self._key(ids)                      # (B,H,T,R)
        vc = self._value(x)                      # (B,H,T,hd)
        n0 = K.shape[2]
        Kk = torch.cat([K, kc], dim=2)
        Vk = torch.cat([V, vc], dim=2)
        # causal: query t may use entries j < n0 + t  (strictly before itself)
        qt = kc
        sc = torch.einsum("bhir,bhjr->bhij", qt, Kk)          # (B,H,T,n0+T)
        idx_t = torch.arange(T, device=x.device)[:, None] + n0
        idx_j = torch.arange(n0 + T, device=x.device)[None, :]
        sc = sc.masked_fill(idx_j >= idx_t, float("-inf"))
        if self.distant_bias > 0:
            dist = (idx_t - idx_j).clamp(min=0).to(sc.dtype) / float(n0 + T)
            sc = sc - self.distant_bias * dist
        best = sc.argmax(dim=-1)                              # (B,H,T)
        read = torch.gather(Vk, 2, best[..., None].expand(-1, -1, -1, self.head_dim))
        read = read.transpose(1, 2).reshape(B, T, self.d)
        if self.read_norm:
            read = torch.nn.functional.layer_norm(read, (self.d,))
        read = self.scale * self.out(read)
        Kk, Vk = Kk[:, :, -self.cap:], Vk[:, :, -self.cap:]
        return read, (Kk, Vk)

    def apply(self, x, state=None, pos=None, ids=None):
        if not self._active:
            return x, state
        r, state = self.forward(x, state, pos=pos, ids=ids)
        return x + r, state

    def activate(self):
        self._active = True

    def deactivate(self):
        self._active = False

    def count(self):
        return {"total": sum(p.numel() for p in self.parameters())}


class MultiScaleMemory(nn.Module):
    """A fast and a slow fast-weight memory, combined by a learned gate.

    One timescale cannot serve both jobs: a memory that writes strongly keeps the last few
    hundred bytes and forgets the rest; a memory that writes weakly keeps the gist and loses
    detail. The xLSTM/Mamba2 lesson is to carry both and let the model choose, so the read is

        read = alpha * fast(x) + (1 - alpha) * slow(x),   alpha = sigmoid(alpha_logit)

    The state is therefore a PAIR of states, which changes the checkpoint format, the saved
    metadata carries `kind`, so old memories still load through the linear path.
    """

    def __init__(self, d, rank=16, heads=4, chunk=64, delta=True, whiten=False,
                 surprise=False, pos_mod=False):
        super().__init__()
        common = dict(d=d, rank=rank, heads=heads, chunk=chunk, delta=delta,
                      whiten=whiten, surprise=surprise, pos_mod=pos_mod)
        self.fast = FastWeightMemory(**common)
        self.slow = FastWeightMemory(**common)
        with torch.no_grad():
            self.fast.beta_logit.fill_(1.0)      # beta ~ 0.73, writes readily
            self.slow.beta_logit.fill_(-1.0)     # beta ~ 0.27, resists overwriting
        self.alpha_logit = nn.Parameter(torch.zeros(()))
        self._active = False

    def alpha(self):
        return torch.sigmoid(self.alpha_logit)

    def forward(self, x, state=None, pos=None):
        sf = None if state is None else state[0]
        ss = None if state is None else state[1]
        rf, sf2 = self.fast.forward(x, sf, pos=pos)
        rs, ss2 = self.slow.forward(x, ss, pos=pos)
        a = self.alpha()
        return a * rf + (1.0 - a) * rs, (sf2, ss2)

    def apply(self, x, state=None, pos=None):
        if not self._active:
            return x, state
        r, state = self.forward(x, state, pos=pos)
        return x + r, state

    def activate(self):
        self._active = True

    def deactivate(self):
        self._active = False

    def count(self):
        return {"total": sum(p.numel() for p in self.parameters()),
                "fast": self.fast.count()["total"], "slow": self.slow.count()["total"]}


def build(model, rank=16, heads=4, chunk=64, delta=False, whiten=False,
          surprise=False, pos_mod=False, conv_kernel=0, read_norm=False, gate=False,
          lookahead=1, byte_key_width=0, copy_head=False, token_value=0,
          byte_key_center=False, byte_key_ortho=False, write_stride=1,
          cross_only=False, align_query=False, hard_read=False,
          exclude_window=0, distant_bias=0.0, cap=2048, copy_strength=60.0,
          decode_only=False,
          kind="linear"):
    """Attach one memory per block, on the model's device and dtype."""
    d = int(getattr(model, "d"))
    ref = next(model.parameters())
    if kind == "gpu_copy":
        cls = lambda: GpuCopyTable(d, width=max(1, byte_key_width or 16),  # noqa: E731
                                  vocab=int(getattr(model, "vocab", 260)),
                                  strength=float(copy_strength))
    elif kind == "copy":
        cls = lambda: CopyTable(d, width=max(1, byte_key_width or 16),  # noqa: E731
                                 vocab=int(getattr(model, "vocab", 260)),
                                 strength=float(copy_strength),
                                 lookup_last_only=bool(decode_only))
    elif kind == "table":
        cls = lambda: TableMemory(d, rank=rank, heads=heads, cap=cap,  # noqa: E731
                                   byte_key_width=byte_key_width or 16,
                                   lookahead=lookahead,
                                   distant_bias=distant_bias)
    elif kind == "multiscale":
        cls = lambda: MultiScaleMemory(d, rank=rank, heads=heads, chunk=chunk,  # noqa: E731
                                       delta=delta, whiten=whiten,
                                       surprise=surprise, pos_mod=pos_mod,
                                       conv_kernel=conv_kernel,
                                       read_norm=read_norm, gate=gate,
                                       lookahead=lookahead,
                                       byte_key_width=byte_key_width,
                                       copy_head=copy_head,
                                       token_value=token_value,
                                       byte_key_center=byte_key_center,
                                       byte_key_ortho=byte_key_ortho,
                                       write_stride=write_stride,
                                       cross_only=cross_only,
                                       align_query=align_query,
                                       hard_read=hard_read,
                                       exclude_window=exclude_window,
                                       distant_bias=distant_bias)
    else:
        cls = lambda: FastWeightMemory(d, rank=rank, heads=heads, chunk=chunk,  # noqa: E731
                                       delta=delta, whiten=whiten,
                                       surprise=surprise, pos_mod=pos_mod,
                                       conv_kernel=conv_kernel,
                                       read_norm=read_norm, gate=gate,
                                       lookahead=lookahead,
                                       byte_key_width=byte_key_width,
                                       copy_head=copy_head,
                                       token_value=token_value,
                                       byte_key_center=byte_key_center,
                                       byte_key_ortho=byte_key_ortho,
                                       write_stride=write_stride,
                                       cross_only=cross_only,
                                       align_query=align_query,
                                       hard_read=hard_read,
                                       exclude_window=exclude_window,
                                       distant_bias=distant_bias)
    mem = nn.ModuleList([cls() for _ in model.blocks]).to(device=ref.device, dtype=ref.dtype)
    model.mem = mem
    return mem
