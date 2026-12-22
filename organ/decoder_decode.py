"""decoder submodule: decoder_decode (split of decoder.py)."""
try:
    from . import decoder as _dec
except ImportError:  # loaded flat
    import decoder as _dec
import os as _os
import sys as _sys
try:
    from .decoder_rust import _PREFIX_STATS, _pick, _trace_handoff, accepts  # noqa: F401
    from .decoder_ckpt import _UTF8Chunks, _ckpt_has_index, _ckpt_id, _ckpt_is_trace, _ckpt_is_v7, _fsm, _keep_mask, _load_key, _note_np, _pick_np_raw, _proposal, _rust_refusal, _rust_required_bits, _sample_temp, _templates_key  # noqa: F401
    from .decoder_meta import EOT, OrderedDict, TOOL_PREFIX, _CACHE, _CACHE_MAX, _DECODE_LOCK, _LOGPROBS, _MISSING, _STATS, _ckpt, _effective_think, _grammar_key, _infer, _lru_get, _lru_put, _rust_only, _think_key, _torch_allowed, _trace_env, os, sys, time  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from decoder_rust import _PREFIX_STATS, _pick, _trace_handoff, accepts  # noqa: F401
    from decoder_ckpt import _UTF8Chunks, _ckpt_has_index, _ckpt_id, _ckpt_is_trace, _ckpt_is_v7, _fsm, _keep_mask, _load_key, _note_np, _pick_np_raw, _proposal, _rust_refusal, _rust_required_bits, _sample_temp, _templates_key  # noqa: F401
    from decoder_meta import EOT, OrderedDict, TOOL_PREFIX, _CACHE, _CACHE_MAX, _DECODE_LOCK, _LOGPROBS, _MISSING, _STATS, _ckpt, _effective_think, _grammar_key, _infer, _lru_get, _lru_put, _rust_only, _think_key, _torch_allowed, _trace_env, os, sys, time  # noqa: F401

def _prefix_tenant(tenant=None):
    """(org, owner, scope) for the prefix cache.

    An explicit argument wins; otherwise the deployment's environment names
    it. The defaults are one local tenant, not "no tenant": the cache key is
    never allowed to be tenant-blind.
    """
    if tenant:
        parts = list(tenant) + ["", "", ""]
        return tuple(str(x) for x in parts[:3])
    return (os.environ.get("REBAR_ORG", "local"),
            os.environ.get("REBAR_USER", "local"),
            os.environ.get("REBAR_SCOPE", "_dec.decode"))

def _common_prefix_len(seqs):
    """Length of the longest prefix every sequence starts with."""
    if not seqs:
        return 0
    n = min(len(s) for s in seqs)
    i = 0
    while i < n and all(s[i] == seqs[0][i] for s in seqs[1:]):
        i += 1
    return i

def _decode_prompt_group(st, prompts, max_new, constrain, templates, on_token,
                         tenant=None):
    """Decode prompts that share a prefix, prefilling that prefix once.

    The prefix's state is snapshotted and restored before each tail. A prompt
    whose restore fails is decoded from a full prefill instead, so a stale or
    rejected snapshot can only cost time, never change the bytes.

    With REBAR_PREFIX_CACHE_DIR set, a prefix another call already decoded is
    restored from the tenant-scoped persistent cache instead of prefilled.
    The cache is keyed by the token prefix and the tenant, and a hit is
    validated against the handle's geometry and position before it is used.
    """
    prefix_len = _common_prefix_len(prompts)
    prefix = prompts[0][:prefix_len]
    cache = _dec._prefix_cache()
    tenant = _prefix_tenant(tenant)
    cached = False
    # Reset before the lookup: a cache restore is validated against a fresh
    # handle (position 0), and a miss would reset anyway before prefilling.
    st.dec.reset()
    if cache is not None and prefix:
        try:
            cached = cache.get(prefix, *tenant, decoder=st.dec)
        except Exception as e:
            sys.stderr.write(
                "rebar decoder: prefix cache read failed (%s)\n" % e)
    row = None
    prefix_row = None
    if cached:
        _PREFIX_STATS["cache_hits"] += 1
        snap = st.snapshot() if st.can_snapshot else None
    else:
        row = st.prefill(prefix)
        prefix_row = list(row) if row is not None else None
        _PREFIX_STATS["prefix_prefills"] += 1
        snap = st.snapshot() if (prefix and st.can_snapshot) else None
        if cache is not None and prefix:
            try:
                if cache.put(prefix, *tenant, decoder=st.dec):
                    _PREFIX_STATS["cache_puts"] += 1
            except Exception as e:
                sys.stderr.write(
                    "rebar decoder: prefix cache write failed (%s)\n" % e)
    outs = []
    try:
        for prompt in prompts:
            tail = prompt[prefix_len:]
            fsm = _fsm(constrain, templates, source="")
            _LOGPROBS.clear()
            sink = _UTF8Chunks(on_token) if on_token is not None else None
            try:
                reused = False
                if snap is not None:
                    try:
                        st.restore(snap)
                        pos = st.dec.position()
                        if pos != prefix_len:
                            raise RuntimeError(
                                "restored position %d, want %d"
                                % (pos, prefix_len))
                        reused = True
                    except Exception as e:
                        sys.stderr.write(
                            "rebar decoder: prefix restore failed, "
                            "re-prefilling (%s)\n" % e)
                        _PREFIX_STATS["fallbacks"] += 1
                if not reused:
                    st.dec.reset()
                    row = st.prefill(prefix)
                    prefix_row = list(row) if row is not None else None
                    _PREFIX_STATS["prefix_prefills"] += 1
                if tail:
                    nxt, lp = st.prefill_pick(tail, _keep_mask(fsm))
                    _LOGPROBS.append(lp)
                else:
                    # No tail: the row after the prefix is the one a fresh
                    # prefill would pick from, and the restored state is that
                    # same state. A cache hit carries the state, not the row,
                    # so this one prompt pays a prefill to get it back.
                    if prefix_row is None:
                        st.dec.reset()
                        row = st.prefill(prefix)
                        prefix_row = list(row) if row is not None else None
                        _PREFIX_STATS["prefix_prefills"] += 1
                    nxt = _pick_np_raw(prefix_row, fsm)
                    _note_np(prefix_row, nxt, fsm)
                _PREFIX_STATS["reused"] += 1 if reused else 0
                out = []
                for _ in range(max_new):
                    if nxt == EOT or nxt == 10 or nxt >= 256:
                        break
                    out.append(nxt)
                    if sink is not None:
                        sink.feed(nxt)
                    if fsm is not None and not fsm.step(nxt):
                        break
                    nxt, lp = st.pick(nxt, _keep_mask(fsm))
                    _LOGPROBS.append(lp)
                outs.append(_proposal(out))
            finally:
                if sink is not None:
                    sink.close()
    finally:
        if snap is not None:
            st.snap_free(snap)
    return outs

def sample_decode(text, k=5, temp=0.7, max_new=320, constrain=None,
                  templates=None, top_p=1.0, seed=None):
    """k sampled RAW decodes (trace + tail) at temperature, stepper path.

    The reasoning path's self-consistency pool: callers filter and vote.
    Stepper-only by design - a copy-gate (v7), an index checkpoint, or a
    think config needs machinery the sampler does not carry, and returns
    [] rather than a silently different distribution. The Rust decoder runs
    the loop natively when it exports rb_sample, and under the canonical
    grammar when it exports rb_sample_masked: the grammar crosses the FFI once
    as a determinized table, so masking costs no Python crossing per byte. The
    torch stepper remains the reference for grammars the table cannot express
    and for older libraries. `top_p` and `seed` are optional additions: the default keeps
    the old full-distribution draw, and a supplied seed replays the same k
    samples. Honors the same 120-byte ceiling as _dec.decode(); holds
    _DECODE_LOCK like every other _dec.decode.
    """
    text = text.strip()
    if not accepts(text):
        return []
    if _dec._effective_think() is not None:
        # SlowStepper refuses think sub-steps (kvcache.py); dropping them
        # here would sample a different distribution than _dec.decode() serves.
        return []
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN_SAMPLE", "0") == "1"
    temp = max(0.05, float(temp))
    top_p = min(1.0, max(1e-6, float(top_p)))
    base_seed = (int.from_bytes(os.urandom(8), "little") if seed is None
                 else int(seed) & 0xFFFFFFFFFFFFFFFF)
    with _DECODE_LOCK:
        # The Rust loop is the serving path when the library has the entry
        # point for this mode. Grammar masking needs rb_sample_masked and a
        # grammar the byte DFA expresses; the feature arms that hold mutable
        # Python state (index, copy gate) keep the torch reference below.
        rust = _dec.backend() == "rust" and not _dec._ckpt_has_index() \
            and not _dec._ckpt_is_v7(_dec._ckpt())
        if rust:
            st = _dec._rust()
            dec = getattr(st, "dec", None)
            need = _rust_required_bits()
            caps = int(getattr(dec, "features", 0) or 0)
            rust = (st is not None and (not need or not (need & ~caps)))
        if rust and not constrain:
            rust = bool(getattr(dec, "can_sample", False))
        table = None
        if rust and constrain:
            table = _rust_mask_table(_fsm(constrain, templates))
            rust = table is not None and bool(
                getattr(dec, "can_sample_masked", False))
        if rust:
            prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
            outs = []
            for i in range(max(1, int(k))):
                dec.reset()
                if table is not None:
                    ids = dec.sample_masked(prompt, max_new, table, temp,
                                            top_p, base_seed + i)
                else:
                    ids = dec.sample(prompt, max_new, temp, top_p,
                                     base_seed + i)
                body = bytearray()
                for b in ids:
                    if b in (EOT, 10) or b >= 256:
                        break
                    body.append(b)
                outs.append(bytes(body).decode("utf-8", "replace"))
            return outs
        m, torch, _pidx, base_state = _dec._load()
        if base_state is not None or hasattr(m, "copy_gate"):
            return []
        from .kvcache import SlowStepper
        prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
        outs = []
        with _infer(torch):
            for _ in range(max(1, int(k))):
                st = SlowStepper(m, window=int(getattr(m, "window", 128)))
                fsm = _fsm(constrain, templates) if constrain else None
                row = st.chunk(torch.tensor([prompt],
                                            dtype=torch.long))[0, -1].float()
                body = []
                for _step in range(max_new):
                    p = torch.softmax(row / float(temp), dim=-1)
                    if p.shape[-1] > 256:
                        # Specials are not proposals, but EOT is the stop
                        # signal: zeroing the whole tail made `nxt == EOT`
                        # dead and forced every sample to max_new. Keep
                        # EOT's own mass, drop the rest, renormalise.
                        _eot = p[EOT] if EOT < p.shape[-1] else None
                        p = p.clone()
                        p[256:] = 0
                        if _eot is not None:
                            p[EOT] = _eot
                    if fsm is not None:
                        allow, term = fsm.allowed()
                        ids = [c for c in allow if 0 <= c < 256]
                        if term:
                            ids.append(10)
                        if not ids:
                            break
                        mask = torch.zeros_like(p)
                        mask[torch.tensor(ids, dtype=torch.long,
                                          device=p.device)] = 1.0
                        p = p * mask
                    _total = p.sum()
                    if not bool(torch.isfinite(_total)) or float(_total) <= 0:
                        break
                    p = p / _total
                    nxt = int(torch.multinomial(p, 1))
                    if nxt in (EOT, 10):
                        break
                    body.append(nxt)
                    if fsm is not None and not fsm.step(nxt):
                        break
                    row = st.byte(torch.tensor([[nxt]],
                                               dtype=torch.long))[0, -1].float()
                outs.append(bytes(body).decode("utf-8", "replace"))
    return outs

_BY_DEVICE = OrderedDict()

_BY_DEVICE_MAX = int(os.environ.get("REBAR_DEVICE_CACHE", "2") or 2)

def _model_on(device):
    """The model this process decodes with on `device`, private per device.

    Not the model `_dec._load()` hands out: that one is shared with the single-row
    path, whose loop builds cpu tensors, so moving it would turn a speedup into a
    device mismatch somewhere else at a later call.
    """
    if device in ("", "cpu", None):
        m, torch, pidx, base_state = _dec._load()
        return m, torch, base_state
    _key = (device, _load_key())   # a think/trace toggle is a different model
    hit = _lru_get(_BY_DEVICE, _key)
    if hit is not None:
        return hit
    import copy
    m, torch, pidx, base_state = _dec._load()
    if base_state is not None:
        raise NotImplementedError(
            "a batched _dec.decode of an index checkpoint would share one mutable "
            "index table across every row in the batch; use _dec.decode()")
    copy_of = copy.deepcopy(m).to(device)
    copy_of.eval()
    hit = (copy_of, torch, base_state)
    _lru_put(_BY_DEVICE, _key, hit, _BY_DEVICE_MAX)
    return hit

_SERVE_STATS = {}

#: Optional per-step probe (finding 36 counters). A test harness installs a
#: callable returning a context manager with a `seg(name)` method; product
#: code never sets it, so the loop pays one global lookup per step.
_SERVE_PROBE = None


def _serve_batch_enabled():
    """Whether decode_many may use the unified multi-row Rust stream.

    On by default: the stream answers the same bytes as one decode per row
    and measured 7x the rows/s, so the serialized path is the fallback, not
    the default.  ``REBAR_SERVE_BATCH=0`` (or false/no/off) opts out; any
    refusal inside the stream falls back to serial either way.
    """
    return os.environ.get("REBAR_SERVE_BATCH", "1").strip().lower() \
        not in ("0", "false", "no", "off")


class _NullProbe:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def seg(self, name):
        return self


def _serve_probe(**kw):
    fn = _SERVE_PROBE
    return fn(**kw) if fn is not None else _NullProbe()


def _pick_row(lg, fsm):
    """Argmax over the grammar-allowed entries of one logits row.

    The same choice `_pick_raw` makes with torch: masked entries sit at -1e9,
    so the winner is the allowed entry with the largest logit, ties going to
    the lowest id (sorted ids make max() return the first of equal maxima).
    """
    if fsm is None:
        return max(range(len(lg)), key=lg.__getitem__)
    allow, term = fsm.allowed()
    ids = sorted(c for c in allow if c < len(lg))
    if term:
        ids = sorted(set(ids) | {c for c in (10, EOT) if c < len(lg)})
    if not ids:
        return EOT
    return max(ids, key=lambda c: lg[c])


def _serve_many(texts, max_new, constrain, templates):
    """texts -> proposals through the Rust unified row stream, or None.

    Same contract as one `_dec.decode` per text - same prompt, same grammar,
    same stop bytes, same proposal tail - with the rows of every request in
    one band pass instead of one request at a time under _DECODE_LOCK. The
    per-row grammar and sampling stay here; only the band is Rust's.

    Returns None when this checkpoint or configuration cannot be served that
    way (feature grafts, think, sampling, a library without the entry
    points), and the caller keeps the per-request path.
    """
    st = _dec._rust()
    if st is None or _dec._sample_temp() > 0 \
            or _dec._effective_think() is not None:
        return None
    pool = st.serving()
    if pool is None or not pool.can_batch():
        return None
    texts = [t.strip() for t in texts]
    if any(not accepts(t) for t in texts):
        return None
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    fsms = [_fsm(constrain, templates, source=t) for t in texts]
    # A trace-trained arm emits a free derivation before the grammar takes
    # over at " >> "; the hand-off is the same Python rule the per-request
    # loop uses, stepped once per produced row.
    handles = [_trace_handoff(f, _dec._ckpt_is_trace()) for f in fsms]
    ids = [pool.request([EOT] + list(bytes(t, "utf-8")) + list(TOOL_PREFIX),
                        max_new)
           for t in texts]
    outs = [bytearray() for _ in texts]
    live = {rid: i for i, rid in enumerate(ids)}
    prev = pool.stats()
    while live:
        with _serve_probe(rows_dec=0, rows_pf=0) as st:
            with st.seg("kernel"):
                rows = pool.step()
            now = pool.stats()
            st.rows_dec = now.get("decode_rows", 0) - prev.get("decode_rows", 0)
            st.rows_pf = now.get("prefill_rows", 0) - prev.get("prefill_rows", 0)
            prev = now
            with st.seg("py"):
                # An empty result is not an empty loop: a step can run a
                # prefill slice that completes no request. Only no in-flight
                # and no waiting work is the end - breaking on the first empty
                # step would abandon every request whose prompt had not
                # finished in that band.
                if not rows and pool.in_flight() == 0 and pool.waiting() == 0:
                    break
                for rid, lg in rows:
                    i = live.get(rid)
                    if i is None:
                        continue
                    now, note = handles[i]
                    tok = _pick_row(lg, now())
                    if tok == EOT or tok == 10 or tok >= 256 \
                            or len(outs[i]) >= max_new:
                        pool.finish(rid)
                        live.pop(rid, None)
                        continue
                    outs[i].append(tok)
                    pool.feed(rid, tok)
                    if fsms[i] is not None and note(tok) \
                            and not fsms[i].step(tok):
                        pool.finish(rid)
                        live.pop(rid, None)
    for rid in list(live):
        pool.finish(rid)
    _SERVE_STATS.clear()
    _SERVE_STATS.update(pool.stats())
    return [_proposal(o) for o in outs]


def decode_many(texts, max_new=200, constrain=None, batch=32, device=None,
                templates=None):
    """texts -> proposals, several rows per forward pass.

    Same contract as _dec.decode() - same parser, same stop bytes, same cache, same
    refusal of text over the ceiling - and the same answer byte for byte. What
    changes is the regime. decode() gives the model one row at a time, and at one
    row this checkpoint measured 0.9x the cpu on a gpu
    (training/device_batch_test.py), because a 3.08 M model cannot fill a card
    from a single request under 120 bytes. Rows share the forward pass instead.

    Padding is what makes that safe: a causal model's logits at position p read
    only positions <= p, so a longer row's trailing bytes cannot reach a shorter
    row's cursor. That is checked rather than assumed - batch_decode_test.py
    compares the emitted tokens against _dec.decode() row by row, and padding a batch
    is the one thing here that could be silently wrong.

    device=None keeps the shared cpu model; "cuda" takes the private copy
    _model_on describes. A batched _dec.decode does not make a slow stepper fast, it
    makes the per-row python overhead shared, which is where this audit's cost
    is: ~30 _dec.decode steps at batch 1 per row.

    An index checkpoint falls back to per-row _dec.decode(): the batched forward
    would run trunk-only and look right (and off cpu it refuses, because one
    mutable index table cannot be shared across rows), while _dec.decode() resets
    the trained state and passes the index per row.
    """
    # The batched forward is the trunk only: no trace hand-off, no sampling,
    # no persistent index, no pointer/think/copy/summary/engram machinery.
    # Per-row _dec.decode() carries all of them, so anything the Rust path cannot
    # serve is answered one row at a time rather than by a batched forward
    # that would silently drop the feature.
    device = (device if device is not None
              else os.environ.get("REBAR_DECODER_DEVICE", "") or "cpu")
    cpu = device in ("", "cpu", None)
    need = _rust_required_bits()
    # The unified row stream handles the trace hand-off itself, so the
    # default keeps a trace arm on the Rust path; an explicit opt-out
    # restores the old rule.
    _trace_bail = _dec._ckpt_is_trace() and not _serve_batch_enabled()
    if _trace_bail or _dec._sample_temp() > 0 or _dec._ckpt_has_index() \
            or (need and (_dec.backend() != "rust" or not cpu)):
        return [_dec.decode(t, max_new=max_new, constrain=constrain,
                       templates=templates) for t in texts]
    if cpu and _dec.backend() == "rust":
        # The Rust stepper is incremental: it carries the prefix instead of
        # re-forwarding the padded row per byte. Per-row Rust _dec.decode is
        # therefore the same bytes _dec.decode() serves and the fast regime for
        # this checkpoint (the torch chunk path measured 0.06x it), so the
        # batch machinery is only for the torch fallback - unless the unified
        # row stream is enabled (the default), which batches the same rows in
        # Rust.
        if _serve_batch_enabled():
            served = _serve_many(texts, max_new, constrain, templates)
            if served is not None:
                return served
        return [_dec.decode(t, max_new=max_new, constrain=constrain,
                       templates=templates)
                for t in texts]
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    texts = [t.strip() for t in texts]
    out = [""] * len(texts)
    work = []
    for i, t in enumerate(texts):
        if not accepts(t):
            continue
        key = (t, bool(constrain), int(max_new), _ckpt_id(), _think_key(),
               _templates_key(templates), _grammar_key(), _trace_env())
        hit = _lru_get(_CACHE, key, _MISSING)
        if hit is not _MISSING:
            _STATS["hits"] += 1
            out[i] = hit[0]
            continue
        _STATS["misses"] += 1
        work.append((i, t, key))
    if not work:
        return out
    _LOGPROBS.clear()
    globals()["_dec._LAST_CONF"] = None
    m, torch, _ = _model_on(device)
    step = max(1, int(batch))
    with _DECODE_LOCK:
        for at in range(0, len(work), step):
            chunk = work[at:at + step]
            got = _dec._decode_chunk(m, torch, [t for _, t, _ in chunk], max_new,
                                constrain, device, templates=templates)
            for (i, _, key), proposal in zip(chunk, got):
                out[i] = proposal
                _lru_put(_CACHE, key, (proposal, None), _CACHE_MAX)
    return out

def _decode_chunk(m, torch, texts, max_new, constrain, device,
                  templates=None):
    """Greedy _dec.decode of up to `batch` rows in lockstep, right padded.

    A row that stops early keeps its cursor where it was and is skipped for the
    rest of the chunk: its written bytes are never read again, which is what the
    causal mask guarantees and what the equality gate checks.
    """
    prompts = [[EOT] + list(bytes(t, "utf-8")) + list(TOOL_PREFIX) for t in texts]
    rows_n = len(prompts)
    lens = [len(p) for p in prompts]
    width = max(lens) + max_new
    ids = torch.zeros(rows_n, width, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=device)
    cur = list(lens)
    outs = [[] for _ in range(rows_n)]
    done = [False] * rows_n
    fsm = [_fsm(constrain, templates) for _ in range(rows_n)]
    ar = torch.arange(rows_n, device=device)
    with _dec._batch_threads(torch), _infer(torch):
        for _ in range(max_new):
            # crop to the longest live row: rows that finished early used
            # to force full-width forwards for the whole chunk (the width
            # is prompt+max_new even when every row stopped at ~30 bytes)
            _w = max(cur)
            logits, _ = m(ids[:, :_w],
                          ids_cpu=ids[:, :_w].cpu() if device != "cpu"
                          else ids[:, :_w])
            pos = torch.tensor([c - 1 for c in cur], device=device)
            last = logits[ar, pos]
            live = 0
            for i in range(rows_n):
                if done[i]:
                    continue
                nxt = _pick(torch, last[i], fsm[i])
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    done[i] = True
                    continue
                if fsm[i] is not None and not fsm[i].step(nxt):
                    done[i] = True
                    continue
                outs[i].append(nxt)
                ids[i, cur[i]] = nxt
                cur[i] += 1
                live += 1
            if not live:
                break
    return [_proposal(o) for o in outs]

_MASK_TABLES = {}

def _rust_mask_table(fsm):
    """The Rust-ready DFA for `fsm`, or None when the grammar is not expressible.

    ByteDFA determinizes `Grammar` - the canonical-template language - into an
    immutable integer-state table, so Rust can own the grammar cursor and the
    per-byte loop never calls back into Python. Only the plain template FSM is
    expressible: SourceGrammar (span index), BenchGrammar (tool descriptors),
    TailGrammar/CompoundGrammar and SegmentedFsm carry Python-side state the
    table cannot represent, and their callers stay on the torch reference.
    """
    from .grammar import Grammar, TrieGrammar, dfa_for
    if isinstance(fsm, TrieGrammar):
        dfa = fsm.dfa
    elif type(fsm) is Grammar:
        dfa = dfa_for(fsm.templates)
    else:
        return None
    key = tuple(dfa.templates)
    hit = _MASK_TABLES.get(key)
    if hit is not None and hit[0] is dfa:
        return hit[1]
    from . import decoder_rs
    table = decoder_rs.MaskDfaTable.from_dfa(dfa)
    if len(_MASK_TABLES) >= 4:
        _MASK_TABLES.clear()
    # Keep the dfa beside its table: the cache in grammar.py can be cleared
    # and a recycled id() must never answer for a different grammar.
    _MASK_TABLES[key] = (dfa, table)
    return table

def available():
    return os.path.exists(_dec._ckpt())

def runnable():
    """Whether this process can actually run the model.

    available() answers "the weights are on disk". This answers "and this
    process can use them": the Rust path needs its library and a dump made from
    this checkpoint, the torch path needs torch. A caller that reports a tier
    should ask this rather than infer the answer from a path.
    """
    if not available():
        return False
    if _dec.backend() == "rust":
        return _dec._rust() is not None
    if not _torch_allowed():
        return False
    try:
        import torch  # noqa: F401  (the same lazy import _load_now makes)
    except Exception:
        return False
    return True

def warm():
    """Load the weights and _dec.decode one sentence before anyone asks.

    A cold service otherwise pays for the load inside the first user's
    question, which is longer than a client's patience. Which load that is
    depends on the _dec.backend: the Rust path maps its library and its dump, the
    torch path imports torch and builds the model. Warming the wrong one is how
    a 44 MB deployment becomes a 564 MB one, so the torch load happens only
    when the torch path is the one that will answer.
    """
    if os.environ.get("REBAR_DECODER") != "1":
        return None
    t0 = time.time()
    try:
        if _dec.backend() == "rust":
            if _dec._rust() is None:
                reason = _rust_refusal() or "decoder-rs is not loaded"
                if _rust_only():
                    sys.stderr.write(
                        "rebar decoder warm: no Rust path (%s)\n" % reason)
                    return None
                _dec._load()
        else:
            if _rust_only():
                return None
            _dec._load()
        _dec.decode("add milk to my shopping list")
    except Exception as e:
        sys.stderr.write("rebar decoder warm failed: %s\n" % e)
        return None
    return round((time.time() - t0) * 1000.0, 1)
