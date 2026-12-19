"""decoder submodule: decoder_rust (split of decoder.py)."""
try:
    from . import decoder as _dec
except ImportError:  # loaded flat
    import decoder as _dec
import os as _os
import sys as _sys
try:
    from .decoder_ckpt import _UTF8Chunks, _apply_rust_config, _ckpt_is_trace, _fsm, _keep_mask, _pick_np, _proposal, _rust_refusal, _sample_temp, _warn_once  # noqa: F401
    from .decoder_meta import EOT, MAX_TEXT, TOOL_PREFIX, _LOGPROBS, _effective_think, _infer, _torch_allowed, os, sys  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from decoder_ckpt import _UTF8Chunks, _apply_rust_config, _ckpt_is_trace, _fsm, _keep_mask, _pick_np, _proposal, _rust_refusal, _sample_temp, _warn_once  # noqa: F401
    from decoder_meta import EOT, MAX_TEXT, TOOL_PREFIX, _LOGPROBS, _effective_think, _infer, _torch_allowed, os, sys  # noqa: F401

def _pick(torch, lg, fsm):
    pick = _pick_raw(torch, lg, fsm)
    _LOGPROBS.append(_masked_logprob(torch, lg, pick, fsm))
    return pick

def _masked_logprob(torch, lg, pick, fsm):
    """Log-softmax of `pick` over the same entries the picker allowed.

    rb_step_pick normalizes over its mask, so the torch reference must too:
    otherwise the same _dec.decode reports a different confidence depending on the
    _dec.backend that served it. No allowed entry (an exhausted grammar that the
    picker answered with EOT) scores 0.0, the log-probability of the only
    offered byte.
    """
    if fsm is None:
        return float(lg[pick] - torch.logsumexp(lg.float(), dim=-1))
    allow, term = fsm.allowed()
    ids = [c for c in allow if c < lg.shape[-1]]
    if term:
        for c in (10, EOT):
            if c < lg.shape[-1] and c not in ids:
                ids.append(c)
    if not ids:
        return 0.0
    return float(lg[pick] - torch.logsumexp(lg.float()[ids], dim=-1))

def _pick_raw(torch, lg, fsm):
    """Argmax over the grammar-allowed bytes; termination (EOT/newline) is
    only offered where the FSM sits at a template end, so a constrained
    _dec.decode can never emit a malformed or truncated proposal. Plain argmax
    when no FSM is given. REBAR_DECODE_TEMP>0 samples from the masked
    distribution instead (Best-of-N shadow experiments; torch path only)."""
    if fsm is None:
        masked = lg
    else:
        allow, term = fsm.allowed()
        if not allow and not term:
            return EOT
        # The mask is added to lg, so it must live on lg's device and dtype:
        # a CPU float32 mask against a GPU logits row makes decode_many fail
        # on the first constrained byte (audit find, meta repro).
        vec = torch.full((lg.shape[-1],), -1e9,
                         dtype=lg.dtype, device=lg.device)
        ids = [c for c in allow if c < lg.shape[-1]]
        if ids:
            vec[ids] = 0.0
        if term:
            vec[10] = 0.0
            vec[EOT] = 0.0
        masked = lg + vec
    temp = _dec._sample_temp()
    if temp > 0:
        probs = torch.softmax(masked.float() / temp, dim=-1)
        return int(torch.multinomial(probs, 1).item())
    return int(masked.argmax())

def accepts(text):
    """Whether a request is short enough to be the decoder's business.

    One predicate rather than an inline comparison, so the ceiling can be gated
    at its boundary without loading a model to find out where the boundary is.
    _dec.MAX_TEXT is a byte ceiling (it bounds what the model can see), so the
    comparison is over UTF-8 bytes: a character count lets a short emoji
    string through at four bytes per character.
    """
    if not text:
        return False
    raw = text if isinstance(text, (bytes, bytearray)) \
        else text.encode("utf-8", "replace")
    return len(raw) <= _dec.MAX_TEXT

def _narrate_on():
    return os.environ.get("REBAR_NARRATE", "0") == "1"

def _narrate_begin():
    """Recorder for one traced _dec.decode, or an unavailable stub.

    Hooks on the pointer modules plus a wrapper on _pick (under the
    _dec.decode lock, so the patch is private to this _dec.decode) capture the
    actual generation steps -- including grammar masking -- rather than
    a re-run that might diverge from what was served.
    """
    if _dec.backend() == "rust":
        return {"stub": {"available": False,
                         "reason": "rust _dec.backend: no per-byte internals"}}
    try:
        m = _dec._load()[0]
    except Exception as e:
        return {"stub": {"available": False,
                         "reason": "model load failed: %s" % e}}
    if not hasattr(m, "ptr_q"):
        return {"stub": {"available": False,
                         "reason": "checkpoint has no pointer head"}}
    cap = {"k": [], "q": [], "g": []}
    hooks = [
        m.ptr_k.register_forward_hook(
            lambda _m, _i, o: cap["k"].append(o.detach()[0])),
        m.ptr_q.register_forward_hook(
            lambda _m, _i, o: cap["q"].append(o.detach()[0])),
        m.ptr_gate.register_forward_hook(
            lambda _m, _i, o: cap["g"].append(o.detach()[0])),
    ]
    picks = []
    orig_pick = _pick

    def _rec_pick(torch_, lg, fsm):
        p = orig_pick(torch_, lg, fsm)
        conf = float(torch_.softmax(lg.float(), dim=-1)[p]) \
            if 0 <= p < lg.shape[-1] else 0.0
        picks.append((int(p), conf))
        return p

    globals()["_pick"] = _rec_pick
    return {"cap": cap, "hooks": hooks, "picks": picks,
            "orig_pick": orig_pick, "model": m}

def _narrate_end(state, prompt_ids):
    if state is None:
        return None
    if "stub" in state:
        return state["stub"]
    globals()["_pick"] = state["orig_pick"]
    for h in state["hooks"]:
        h.remove()
    try:
        from . import narrate as _nar
        picks = [(b, c) for b, c in state["picks"] if b < 256]
        events = _nar.events_from_caps(
            state["cap"], float(state["model"].ptr_temp.detach()), picks)
        d = _nar.to_dict(events, list(prompt_ids))
        d["available"] = True
        d["conf_semantics"] = "unmasked softmax prob of the chosen byte"
        return d
    except Exception as e:
        return {"available": False, "reason": "narration failed: %s" % e}

_PREFIX_STATS = {"prefix_prefills": 0, "reused": 0, "fallbacks": 0,
                 "cache_hits": 0, "cache_puts": 0}

def prefix_stats():
    """The shared-prefix counters (see _PREFIX_STATS)."""
    return dict(_PREFIX_STATS)

def _trace_handoff(fsm, trace):
    """The grammar as the trace hand-off sees it, for a _dec.decode loop to step.

    A trace-trained arm emits a free derivation, then `` >> ``, then the
    command the constrained grammar describes. Applying the grammar from the
    first byte masks the derivation away (measured: the same prompt decoded to
    ``none`` through the Rust loop while torch produced the command), so the
    grammar stays off until the marker, and the marker's own bytes are never
    stepped into it. `now()` is the grammar to pick with; `note(nxt)` feeds one
    picked byte and returns whether that byte was in the tail, i.e. whether the
    grammar steps on it. The ordering that matters lives in one function
    instead of being repeated per _dec.backend.
    """
    seen = [not trace]
    tail = []

    def now():
        return fsm if (fsm is not None and seen[0]) else None

    def note(nxt):
        was = seen[0]
        if not seen[0]:
            tail.append(nxt)
            if len(tail) >= 4 and tail[-4:] == [32, 62, 62, 32]:
                seen[0] = True
        return was

    return now, note

def _decode_rust(st, prompt, fsm, max_new, emit=None, trace=False,
                 fused=None, fused_positions=()):
    """The Rust _dec.decode loop: chunk, then one pick per generated byte.

    With rb_step_pick the row never round-trips through Python (`chunk_pick`
    prefills and picks, `pick` advances one byte); without it the old logits
    path is unchanged. Both produce the same proposal and the same _LOGPROBS.
    `emit` receives UTF-8-safe text as each byte is produced; it is called
    before the next model pass, so a consumer sees the first character at
    prefill latency rather than after the answer is complete.

    `trace` turns on the hand-off `_trace_handoff` describes. It is a Python
    rule over the picked bytes, not arithmetic in the port, so the Rust loop
    can serve a trace arm exactly as torch does once it is passed here.
    """
    sink = _UTF8Chunks(emit) if emit is not None else None
    out = []
    now, note = _trace_handoff(fsm, trace)
    rows, adapter = None, ""
    if fused is not None:
        from . import fused_decode
        rows, adapter = fused_decode.rows_for(fused, st, fused_positions)
    injected = False
    try:
        if rows:
            try:
                injected = st.set_fusion(fused_positions, rows,
                                         fused_decode.gain()) > 0
            except Exception as exc:            # noqa: BLE001 - degrade
                # The rows are an optional extra: a refused injection is the
                # baseline decode with a reason in the trace, never a failed
                # turn.
                rows, adapter = None, "fusion set failed: %s" % exc
            if rows and not injected:
                rows, adapter = None, "the decoder refused the memory rows"
        if getattr(st, "can_pick", False):
            nxt, lp = st.chunk_pick(prompt, _keep_mask(now()))
            _LOGPROBS.append(lp)
            for _ in range(max_new):
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                out.append(nxt)
                if sink is not None:
                    sink.feed(nxt)
                if fsm is not None and note(nxt) and not fsm.step(nxt):
                    break
                nxt, lp = st.pick(nxt, _keep_mask(now()))
                _LOGPROBS.append(lp)
        else:
            nxt = _pick_np(st.chunk(prompt), now())
            for _ in range(max_new):
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                out.append(nxt)
                if sink is not None:
                    sink.feed(nxt)
                if fsm is not None and note(nxt) and not fsm.step(nxt):
                    break
                nxt = _pick_np(st.byte(nxt), now())
    finally:
        if injected:
            st.clear_fusion()
        if sink is not None:
            sink.close()
    result = _proposal(out)
    if fused is not None:
        from . import fused_decode
        fused_decode.note_proposal(result, fused, "" if injected else adapter,
                                   rows=len(rows or ()) if injected else 0,
                                   reason="injected" if injected else adapter)
    return result

_RUST_PROMPT_MAX = 8192   # the port's documented prompt ceiling

def _rust_prompt_limit(st):
    """The longest prompt the Rust path may prefill.

    The port's documented ceiling is 8192 bytes (`_dec.decode_prompt` refuses
    beyond it). rb_window is the carried window, not a sequence limit, but a
    port that reports a larger window is allowed to use it: the limit never
    shrinks below what the library says it can carry.
    """
    try:
        carried = int(st.dec.window)
    except (AttributeError, TypeError, ValueError):
        carried = 0
    return max(_RUST_PROMPT_MAX, carried)

def _decode(text, max_new, constrain, prompt_ids=None, templates=None,
            emit=None, fused=None):
    """One pass through the model. decode() holds the contract and the cache."""
    _LOGPROBS.clear()
    if fused is not None:
        try:
            from . import fused_decode
            templates = fused_decode.value_templates(templates, fused)
        except Exception:
            pass
    fsm = _fsm(constrain, templates, source=text)
    prompt = (list(prompt_ids) if prompt_ids is not None
              else [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX))
    fused_positions = ()
    if fused is not None:
        try:
            from . import fused_decode
            prompt, fused_positions = fused_decode.embed_prefix(prompt, fused)
        except Exception:
            fused_positions = ()
    rust_error = ""
    if _dec.backend() == "rust":
        st = _dec._rust()
        if st is not None:
            if len(prompt) > _rust_prompt_limit(st):
                _warn_once(
                    "prompt_limit",
                    "rebar decoder: prompt of %d bytes exceeds the Rust "
                    "path's limit; refusing\n" % len(prompt))
                return ""
            try:
                # The think recipe and copy-gate switch are process state and
                # are not part of the handle's snapshot: set them before the
                # chunk that resets the _dec.decode state.
                _apply_rust_config(st)
                return _decode_rust(st, prompt, fsm, max_new, emit=emit,
                                     trace=_dec._ckpt_is_trace(), fused=fused,
                                     fused_positions=fused_positions)
            except Exception as e:
                if not _torch_allowed():
                    # Serving does not fall back: a Rust failure is a failure
                    # to report, not a reason to import torch behind it.
                    raise
                rust_error = str(e)
                sys.stderr.write(
                    "rebar decoder: the rust path failed, falling back (%s)\n"
                    % e)
        elif not _torch_allowed():
            raise RuntimeError(
                "the Rust decoder cannot serve this turn: %s"
                % (_rust_refusal() or "decoder-rs is not loaded"))
    m, torch, pidx, base_state = _dec._load()
    if base_state is not None:
        pidx.table.copy_(base_state[0])
        pidx.seen.copy_(base_state[1])
        if len(base_state) > 2:
            pidx.fp.copy_(base_state[2])
            pidx.pos.copy_(base_state[3])
            pidx.age.copy_(base_state[4])
    out = []
    # Trace hand-off: a trace-trained ckpt emits "derivation >> command";
    # the grammar FSM must stay off during the free-form prefix and take
    # over only after the marker, or it masks the derivation away.
    _trace = bool(getattr(m, "trace_format", False))
    _seen = [False]
    _tail = []

    def _fsm_now():
        return fsm if (fsm is not None and (not _trace or _seen[0])) else None

    def _note(nxt):
        if _trace and not _seen[0]:
            _tail.append(nxt)
            if len(_tail) >= 4 and _tail[-4:] == [32, 62, 62, 32]:
                _seen[0] = True
        return _seen[0]

    # Narration hands captured tensors to a later phase, so it keeps no_grad;
    # a plain _dec.decode's tensors never escape and inference_mode is safe.
    with (_infer(torch) if not _narrate_on() else torch.no_grad()):
        if base_state is None and _dec._effective_think() is None:
            # weights-only doctrine: constant-cost windowed _dec.decode. The
            # SlowStepper replays the tile parts (z/bank/slow) per 64-byte
            # boundary and carries the 193-key window, so each byte costs one
            # block pass instead of a full re-forward (kvcache.py; equality
            # checked bit-exact against forward() before this shipped).
            from .kvcache import SlowStepper
            st = SlowStepper(m, window=int(getattr(m, "window", 128)))
            _mixer = None
            if hasattr(m, "copy_gate") \
                    and os.environ.get("REBAR_COPYGATE", "1") != "0":
                from copyfix2 import StreamingCopyMixer
                _mixer = StreamingCopyMixer(m)
                for _b in prompt:
                    _mixer.observe(_b)
            def _row(_lg):
                return _mixer.row(_lg) if _mixer is not None else _lg
            logits = st.chunk(torch.tensor([prompt], dtype=torch.long))
            nxt = _pick(torch, _row(logits[0, -1]), _fsm_now())
            for _ in range(max_new):
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                _was_tail = _seen[0] or not _trace
                out.append(nxt)
                _note(nxt)
                if fsm is not None and _was_tail and not fsm.step(nxt):
                    break
                if _mixer is not None:
                    _mixer.observe(nxt)
                logits = st.byte(torch.tensor([[nxt]], dtype=torch.long))
                nxt = _pick(torch, _row(logits[0, -1]), _fsm_now())
        else:
            # index-model checkpoint: the index mutates per _dec.decode, and the
            # stepper does not carry it, so this path keeps the full forward.
            for _ in range(max_new):
                ids = torch.tensor([prompt + out], dtype=torch.long)
                logits, _ = m(ids, ids_cpu=ids, persistent_index=pidx)
                nxt = _pick(torch, logits[0, -1], _fsm_now())
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                _was_tail = _seen[0] or not _trace
                out.append(nxt)
                _note(nxt)
                if fsm is not None and _was_tail and not fsm.step(nxt):
                    break
    result = _proposal(out)
    if fused is not None:
        from . import fused_decode
        if fused_decode.on("memory"):
            # The memory rows are a Rust injection; this path cannot apply
            # them. Say so instead of returning bytes that look fused.
            fused_decode.note_fallback(
                "memory rows need the Rust decoder%s"
                % (": " + rust_error if rust_error else ""), fused)
    return result
