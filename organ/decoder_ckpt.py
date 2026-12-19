"""decoder submodule: decoder_ckpt (split of decoder.py)."""
try:
    from . import decoder as _dec
except ImportError:  # loaded flat
    import decoder as _dec
import os as _os
import sys as _sys
try:
    from .decoder_meta import EOT, OrderedDict, PARENT, _LOGPROBS, _MISSING, _RS_COPY_GATE, _RS_ENGRAM, _RS_INDEX, _RS_POINTER, _RS_SUMMARIES, _RS_THINK, _ckpt, _ckpt_meta, _effective_think, _lru_get, _lru_put, _think_key, _trace_env, _window_key, codecs, json, math, os, sys  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from decoder_meta import EOT, OrderedDict, PARENT, _LOGPROBS, _MISSING, _RS_COPY_GATE, _RS_ENGRAM, _RS_INDEX, _RS_POINTER, _RS_SUMMARIES, _RS_THINK, _ckpt, _ckpt_meta, _effective_think, _lru_get, _lru_put, _think_key, _trace_env, _window_key, codecs, json, math, os, sys  # noqa: F401

def _templates_key(templates):
    """Content identity of a caller's template list, never its id().

    id() is reusable after garbage collection and blind to a mutated list,
    so an id-keyed cache can answer a different grammar's question with the
    previous grammar's bytes. The tuple is the content; unhashable entries
    fall back to their repr.
    """
    if not templates:
        return 0
    if not isinstance(templates, (list, tuple)):
        # _dec.decode()/_dec.decode_prompt() materialize one-shot iterables first
        # (_templates_once); a direct caller's non-sequence keeps its id as
        # the conservative key rather than being consumed here.
        return id(templates)
    t = tuple(templates)
    try:
        hash(t)
    except TypeError:
        return repr(t)
    return t

def _templates_once(templates):
    """Materialize a one-shot template iterable before it is keyed or read.

    An id-keyed generator aliases its own exhausted future: the first _dec.decode
    caches under id(g), and the second call with the same g would hit that
    answer instead of decoding the (now empty) grammar. A list is copied once
    here and then used for both the key and _fsm.
    """
    if templates is None or isinstance(templates, (list, tuple)):
        return templates
    return list(templates)

_JSON_CACHE = OrderedDict()

_JSON_MAX = 16

def _json_cached(path):
    """json.load(path), cached by the file's (mtime_ns, size) identity.

    The grammar and canonical template files are read on every _dec.decode and
    change only when an operator rewrites them, so the stat is the cache key:
    a rewritten file is a different identity and is re-read, a stale one is
    never served. Callers must treat the result as read-only.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    hit = _lru_get(_JSON_CACHE, key, _MISSING)
    if hit is not _MISSING:
        return hit
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    _lru_put(_JSON_CACHE, key, data, _JSON_MAX)
    return data

def _ckpt_id():
    """Checkpoint identity: path plus the file's mtime and size."""
    p = _dec._ckpt()
    try:
        st = os.stat(p)
        return (p, st.st_mtime_ns, st.st_size)
    except OSError:
        return (p, 0, 0)

def _load_key():
    """Everything _dec._load_now bakes into the model besides the weights.

    The checkpoint identity covers the arm's recorded config, but the think
    config and the trace switch are process state that can change after a
    load. A model kept under the old identity would _dec.decode under a recipe
    the operator already turned off (audit find: naive:2 then off kept
    n_passes=2, and SlowStepper refused the whole _dec.decode).
    """
    # The Rust loader reads its precision/window/pool switches once at load
    # time too. Keeping them out of the cache identity let an old handle serve
    # with the previous precision or window after an operator changed them.
    rust_env = tuple(os.environ.get(name, "").strip() for name in (
        "REBAR_RS_F16", "RB_WINDOW", "RB_POOL", "RB_GEMM", "RB_POOL_GROUP",
        "RB_NOEXP", "RB_PROFILE",
    ))
    return (_ckpt_id(), _think_key(), _trace_env(), rust_env, _window_key())

def _ckpt_arm_flags():
    """(pointer_head, trace_format, has_index) of the selected checkpoint,
    cached by checkpoint identity with the rest of its metadata."""
    try:
        return _ckpt_meta()["flags"]
    except Exception:
        return (False, False, False)

def _ckpt_has_pointer():
    return _ckpt_arm_flags()[0]

def _ckpt_is_trace():
    return _ckpt_arm_flags()[1] or _trace_env()

def _ckpt_has_index():
    """True when the selected checkpoint carries a persistent index state.

    The batched path shares one forward across rows and cannot carry one
    mutable index table per row; callers that need the index must go
    through the per-row _dec.decode().
    """
    return _ckpt_arm_flags()[2]

def _rust_required_bits():
    """The rb_features capability bits this checkpoint's _dec.decode needs.

    Each optional feature the arm uses is one bit: pointer head, think,
    copy gate (only while REBAR_COPYGATE allows it), persistent index,
    engram and summarised carry. A library that does not report a bit
    cannot serve that feature, so _dec.backend() keeps the torch path.
    """
    bits = 0
    if _dec._ckpt_has_pointer():
        bits |= _RS_POINTER
    if _dec._effective_think() is not None:
        bits |= _RS_THINK
    if _dec._copygate_on(_dec._ckpt()):
        bits |= _RS_COPY_GATE
    if _dec._ckpt_has_index():
        bits |= _RS_INDEX
    meta = _ckpt_meta()
    if meta.get("engram"):
        bits |= _RS_ENGRAM
    if int(meta.get("summary_tiles", 0) or 0) > 0:
        bits |= _RS_SUMMARIES
    return bits

def _rust_caps():
    """rb_features of the loaded Rust handle, or 0 when it cannot load."""
    st = _dec._rust()
    dec = getattr(st, "dec", None)
    return int(getattr(dec, "features", 0) or 0)

def _apply_rust_config(st):
    """Set the think recipe and feature mask on a Rust handle.

    Called on load and again before every Rust _dec.decode: the configuration is
    not part of a snapshot and REBAR_COPYGATE can change between decodes
    without changing the handle's cache key. An older library without the
    setters keeps its defaults, and _dec.backend() has already refused any
    feature it cannot serve.
    """
    dec = getattr(st, "dec", None)
    if dec is None:
        return
    set_think = getattr(dec, "set_think", None)
    if set_think is not None:
        set_think(_dec._effective_think())
    set_copygate = getattr(dec, "set_copygate", None)
    caps = int(getattr(dec, "features", 0) or 0)
    if set_copygate is not None and caps & _RS_COPY_GATE:
        set_copygate(os.environ.get("REBAR_COPYGATE", "1") != "0")

_WARNED = set()

def _warn_once(key, message):
    """Write `message` to stderr once per process for `key`."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    sys.stderr.write(message)

def _ckpt_is_v7(ckpt):
    """True when the checkpoint carries copy_gate.* weights (Rebar7)."""
    try:
        return bool(_ckpt_meta(ckpt)["is_v7"])
    except Exception:
        return False

def _copygate_on(ckpt):
    return os.environ.get("REBAR_COPYGATE", "1") != "0" and _dec._ckpt_is_v7(ckpt)

def _copygate_key():
    """The copy-gate arithmetic a cached answer was produced under.

    REBAR_COPYGATE changes the model's output on a v7 arm, so an answer
    decoded with the gate on must never be served for a _dec.decode with it off.
    On an arm without copy-gate weights the switch changes nothing and the
    key stays constant.
    """
    return _dec._copygate_on(_dec._ckpt())

def _rust_refusal():
    """Why the Rust path cannot serve right now, or None when it can.

    Loading is allowed here: the callers are the _dec.decode path and the warm-up
    thread, never /healthz (which reports the state the warm-up recorded).
    Naming the reason matters more than the boolean: "torch silently served"
    was how a stale dump or a missing feature bit stayed invisible.
    """
    if _dec._sample_temp() > 0:
        return "sampling (REBAR_DECODE_TEMP>0) is not wired into the served Rust loop"
    need = _rust_required_bits()
    if need:
        caps = _rust_caps()
        if not caps or (need & ~caps):
            return ("the Rust library lacks feature bits 0x%x (it reports 0x%x)"
                    % (need, caps))
    try:
        from . import decoder_rs
    except Exception as e:
        return "decoder_rs cannot be imported: %s" % e
    try:
        if need & _RS_INDEX:
            ok = decoder_rs.fresh(_dec._ckpt(), allow_index=True)
        else:
            ok = decoder_rs.fresh(_dec._ckpt())
    except Exception as e:
        return "the dump check failed: %s" % e
    if not ok:
        return ("no fresh Rust dump for %s (dump_decoder_weights.py writes it)"
                % _dec._ckpt())
    if _dec._rust() is None:
        return "decoder-rs refused the load"
    return None

def rust_reason():
    """The Rust path's state as one string: 'ready' or the refusal reason."""
    return _rust_refusal() or "ready"

def _pick_np(lg, fsm):
    best = _pick_np_raw(lg, fsm)
    _note_np(lg, best, fsm)
    return best

def _note_np(lg, best, fsm=None):
    """Record the picked byte's log-softmax over the allowed entries.

    The native rb_step_pick normalizes over the mask it was given, so the
    Python pickers must use the same normalizer or one _dec.decode reports a
    different confidence depending on which _dec.backend served it.
    """
    keep = _keep_mask(fsm)
    vals = lg if keep is None else [lg[i] for i in range(len(lg)) if keep[i]]
    if not vals:
        _LOGPROBS.append(0.0)
        return
    top = max(vals)
    _LOGPROBS.append(
        lg[best] - top - math.log(sum(math.exp(v - top) for v in vals)))

def _pick_np_raw(lg, fsm):
    """_pick over a plain sequence: same masking, no torch and no numpy.

    The row is 260 numbers and the loop is a few microseconds, which is cheaper
    than the import that would make it a vector op.
    """
    if fsm is None:
        best = 0
        for i in range(1, len(lg)):
            if lg[i] > lg[best]:
                best = i
        return best
    allow, term = fsm.allowed()
    if not allow and not term:
        return EOT
    keep = bytearray(len(lg))
    for c in allow:
        if c < len(lg):
            keep[c] = 1
    if term:
        keep[10] = 1
        keep[EOT] = 1
    best, bestv = 0, None
    for i in range(len(lg)):
        v = lg[i] if keep[i] else lg[i] - 1e9
        if bestv is None or v > bestv:
            best, bestv = i, v
    return best

def battery_templates():
    """The shipped model's canonical templates + 'none', parsed from the
    training-data source (no import: intent_data has heavy side effects;
    the regex reads exactly what the generator trains on). A different
    deployment passes its own templates to Grammar instead.

    The parse is cached by the source file's identity: _fsm asks for it on
    every constrained _dec.decode, and re-reading a training module per byte is
    what the cache exists to prevent."""
    import re
    override = os.environ.get("REBAR_CANONICAL_TEMPLATES", "")
    if override and os.path.exists(override):
        loaded = _json_cached(override)
        if loaded is None:
            raise ValueError("could not read %s" % override)
        templates = loaded if isinstance(loaded, list) else loaded.get("templates", [])
        return list(templates) + ["none"]
    src_path = os.path.join(PARENT, "training", "intent_data.py")
    if not os.path.exists(src_path):
        src_path = os.path.join(PARENT, "intent_data.py")
    try:
        st = os.stat(src_path)
        key = ("battery", src_path, st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    if key is not None:
        hit = _lru_get(_JSON_CACHE, key, _MISSING)
        if hit is not _MISSING:
            return list(hit)
    with open(src_path) as fh:
        src = fh.read()
    # Both canonical lists feed the grammar: CANONICALS is the record lane's
    # corpus and CODE_CANONICALS the code lane's commands. Parse each block by
    # its own line-anchored assignment - a plain split on "CANONICALS = ["
    # would match inside "CODE_CANONICALS = [" and read the wrong list.
    templates = []
    for name in ("CANONICALS", "CODE_CANONICALS"):
        marker = re.search(r"(?m)^%s = \[" % name, src)
        if marker is None:
            continue
        block = src[marker.end():].split("\n]", 1)[0]
        templates.extend(re.findall(r'\("([^"]+)"', block))
    if not templates:
        raise RuntimeError("no canonical templates found in intent_data.py")
    result = templates + ["none"]
    if key is not None:
        _lru_put(_JSON_CACHE, key, tuple(result), _JSON_MAX)
    return result

def _tail_mode():
    return os.environ.get("REBAR_CONSTRAIN_TAIL", "0") == "1"

def _trace_max():
    try:
        return max(0, int(os.environ.get("REBAR_TRACE_MAX", "0") or 0))
    except (TypeError, ValueError):
        return 0

def _tail_fsm(tmpls):
    from .grammar import CompoundGrammar, TailGrammar
    try:
        max_clauses = int(os.environ.get("REBAR_MAX_CLAUSES", "2") or 2)
    except (TypeError, ValueError):
        max_clauses = 2
    inner = CompoundGrammar(list(tmpls), max_clauses=max_clauses)
    return TailGrammar(inner, trace_max=_trace_max())

def _fsm(constrain, templates=None, source=""):
    """The grammar a constrained _dec.decode steps, or None for a free _dec.decode.

    `templates` (the caller's live registry-derived canonical forms,
    plans/rebar-benchmarks.md step 3) wins over the env-file/battery
    defaults: without it a constrained _dec.decode can only emit battery
    shapes, forcing new-tool turns into wrong canonicals. The caller
    keeps the list object stable across calls (cache keys fingerprint
    its identity), rebuilding it only when the registry changes.
    """
    if not constrain:
        return None
    span_index = bool(os.environ.get("REBAR_SPAN_INDEX") == "1" and source)
    tail = _tail_mode()
    # Shared determinized DFA by default: the language is identical to the
    # per-_dec.decode NFA (grammar_dfa_test compares them) and stepping is a dict
    # lookup instead of a set walk. 0 keeps the older NFA path.
    _dfa_raw = (os.environ.get("REBAR_GRAMMAR_DFA", "1") or "1").strip().lower()
    use_dfa = bool(tail or _dfa_raw not in ("0", "off", "false", "no"))
    if templates:
        tmpls = list(templates)
        if tail:
            return _tail_fsm(tmpls)
        if use_dfa:
            from .grammar import TrieGrammar, dfa_for
            return TrieGrammar(dfa_for(tuple(tmpls)))
        from .grammar import Grammar, SourceGrammar
        fsm = (SourceGrammar(source, tmpls) if span_index
               else Grammar(tmpls))
        if os.environ.get("REBAR_GRAMMAR_SEGMENTED") == "1":
            from .grammar import SegmentedFsm
            return SegmentedFsm(fsm)
        return fsm
    try:
        from .grammar import Grammar
    except ImportError:
        # loaded as a flat module (script mode)
        from grammar import Grammar
    tp = os.environ.get("REBAR_GRAMMAR_TEMPLATES", "")
    loaded = None
    if tp and os.path.exists(tp):
        loaded = _json_cached(tp)
    if isinstance(loaded, dict) and "bench" in loaded:
        from .grammar import BenchGrammar
        return BenchGrammar(loaded["bench"])
    from .grammar import Grammar, SourceGrammar
    _base = loaded if loaded else battery_templates()
    if tail:
        return _tail_fsm(_base)
    if use_dfa:
        from .grammar import TrieGrammar, dfa_for
        return TrieGrammar(dfa_for(tuple(_base)))
    fsm = (SourceGrammar(source, _base) if span_index
           else Grammar(_base))
    if os.environ.get("REBAR_GRAMMAR_SEGMENTED") == "1":
        from .grammar import SegmentedFsm
        return SegmentedFsm(fsm)
    return fsm

def _proposal(out):
    """The bytes the model emitted, reduced to the canonical tail."""
    raw = bytes(out).decode("utf-8", "replace").strip()
    if " >> " in raw:
        raw = raw.rsplit(" >> ", 1)[1].strip()
    return raw

class _UTF8Chunks:
    """Turn a byte stream into complete UTF-8 strings for a live consumer.

    An incremental decoder holds a partial multi-byte character until its
    continuation bytes arrive, so a callback never receives half a character.
    Invalid bytes become U+FFFD at the point they are known to be invalid,
    which is the same replacement the buffered `_proposal` path applies.
    """

    def __init__(self, emit):
        self._emit = emit
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")

    def feed(self, byte):
        text = self._dec.decode(bytes((byte,)))
        if text:
            self._emit(text)

    def close(self):
        text = self._dec.decode(b"", final=True)
        if text:
            self._emit(text)

def _engram_class():
    """model/engram.py's Engram, even when a research script owns the name.

    `research/scripts/engram.py` is a different module with the same
    basename, so a plain `from engram import Engram` in a process that
    imported the research reference first would get the additive logit
    engram instead of the residual one. Load the model module by path under
    a private name.
    """
    name = "_rebar_model_engram"
    mod = sys.modules.get(name)
    if mod is None:
        import importlib.util
        path = os.path.join(PARENT, "model", "engram.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod.Engram

def _residual_engram_geometry(state):
    """(tables, dim, bits, d) inferred from engram.* weights, or None.

    The residual engram's state is `engram.tables.<i>.weight` shaped
    (buckets, dim) plus one `engram.proj.weight` shaped (d, dim * n). The
    additive logit engram has `engram.proj.<i>.weight` instead and is not
    this shape; the caller refuses it by name.

    `tables` is the table count, which is also the order count. The actual
    n-gram orders are not recoverable from weights, so the caller uses the
    conventional (2, 3, 4, ...) unless arm_kw records them.
    """
    tables = {}
    proj = None
    for key, value in state.items():
        key = str(key)
        if key == "engram.proj.weight":
            if not hasattr(value, "shape"):
                return None
            proj = value
        elif key.startswith("engram.tables.") and key.endswith(".weight"):
            try:
                i = int(key[len("engram.tables."):-len(".weight")])
            except ValueError:
                return None
            if not hasattr(value, "shape"):
                return None
            tables[i] = value
    if not tables or proj is None:
        return None
    if sorted(tables) != list(range(len(tables))):
        return None
    shape = tuple(tables[0].shape)
    if len(shape) != 2:
        return None
    n_buckets, dim = int(shape[0]), int(shape[1])
    if n_buckets < 2 or n_buckets & (n_buckets - 1):
        return None
    if any(tuple(t.shape) != (n_buckets, dim) for t in tables.values()):
        return None
    pshape = tuple(proj.shape)
    if len(pshape) != 2 or pshape[1] != dim * len(tables) or pshape[0] < 1:
        return None
    return {"tables": len(tables), "dim": dim,
            "bits": n_buckets.bit_length() - 1, "d": int(pshape[0])}

def _engram_orders(ckpt, raw, tables):
    """The n-gram orders for `tables`, recorded by the arm or the fallback.

    Weights cannot say which orders trained the tables. arm_kw's record is
    used when it is a positive integer list of the right length; otherwise
    the conventional (2, 3, ...) is used, exactly like the Rust loader. A
    record that is present but malformed is refused by name rather than
    silently replaced by the fallback.
    """
    if raw is None:
        return tuple(range(2, 2 + tables))
    if isinstance(raw, str):
        raw = [part for part in raw.split(",") if part.strip()]
    try:
        nums = [float(o) for o in raw]
    except (TypeError, ValueError):
        raise RuntimeError(
            "checkpoint %s records engram_orders %r that is not a list of "
            "integers" % (ckpt, raw))
    if any(not math.isfinite(o) or o != int(o) for o in nums):
        raise RuntimeError(
            "checkpoint %s records engram_orders %r that is not a list of "
            "integers" % (ckpt, raw))
    orders = [int(o) for o in nums]
    if any(o < 1 for o in orders):
        raise RuntimeError(
            "checkpoint %s records non-positive engram_orders %r"
            % (ckpt, orders))
    if len(orders) != tables:
        # Same fallback as the Rust loader: a stale count is not geometry.
        return tuple(range(2, 2 + tables))
    return tuple(orders)

def _sample_temp():
    try:
        return max(0.0, float(os.environ.get("REBAR_DECODE_TEMP", "0") or 0))
    except ValueError:
        return 0.0

def _keep_mask(fsm):
    """The allowed-byte mask `_pick_np_raw` would apply, or None for free _dec.decode.

    One rule, two consumers: the Python picker and the native rb_step_pick, so
    constrained _dec.decode cannot drift between the two backends. An exhausted
    grammar masks down to EOT, which is the byte `_pick_np_raw` returns when
    nothing is allowed and termination is not offered.
    """
    if fsm is None:
        return None
    allow, term = fsm.allowed()
    try:
        from . import decoder_rs
        n = decoder_rs.VOCAB
    except Exception:
        n = 260
    keep = bytearray(n)
    for c in allow:
        if c < n:
            keep[c] = 1
    if term:
        keep[10] = 1
        keep[EOT] = 1
    if not allow and not term:
        keep[EOT] = 1
    return keep

