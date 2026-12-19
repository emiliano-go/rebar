"""REBAR intent decoder - inference side (build-order item 2).

Loads the intent-tuned byte model (train_intent.py output) on CPU and maps
messy user text -> a canonical doorman command (or ""). The decoder is a
translator ONLY: tool_ctl replays its proposal through the full deterministic
pipeline (secret scan, routing, validators, confirm gates), so a bad proposal
degrades to the doorman's original refusal and nothing else.

Weights-only doctrine: the model runs WITHOUT the persistent index
(use_index=False both at train and inference time), so the skill survives a
fresh session. Enabled by env REBAR_DECODER=1; checkpoint path REBAR_INTENT_CKPT,
then the promoted pointer, then the shipped arm under models/, then the
legacy absolute fallback named in organ/paths.py.

Two inferences in the same process cost what one costs. The decoder never sees
the user's records, so a proposal is a function of the text and the weights
alone, and decode() answers a repeat from memory (REBAR_DECODE_CACHE, 512
entries, 0 disables). warm() pays the load at boot instead of inside somebody's
first question.
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import codecs
import json
import math
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
# The window profiles live in the system layer beside organ/, and this module is
# also imported from worktrees where only the model directory was put on the
# path. Add the repository root explicitly rather than assuming the caller ran
# from it.
if PARENT not in _sys.path:
    _sys.path.insert(0, PARENT)
from organ import window_profiles as _window_profiles  # noqa: E402
from constants import EOT  # noqa: E402  (model/constants.py, path set above)
TOOL_PREFIX = b"\ntool> "
def _max_text():
    """The longest request the decoder will accept, in bytes.

    The default stays 120 because a request longer than the model's window is
    not what the served tier is for: refusing it costs nothing, whereas
    inventing an answer for text the model cannot see costs an owner's trust.
    A measurement raises the ceiling through REBAR_DECODER_MAX_TEXT, because
    the alternative is to claim a long window without ever putting one in
    front of the model.
    """
    try:
        return max(1, int(os.environ.get("REBAR_DECODER_MAX_TEXT", "")))
    except (TypeError, ValueError):
        return 120


MAX_TEXT = _max_text()  # longer requests are not the decoder's business

_M = None
_M_ID = None
_RS = None      # the loaded rust stepper, or False once it has been refused
_MISSING = object()
# rb_features capability bits (organ.decoder_rs.FEATURE_*). Restated so
# backend routing can name them without importing the Rust module.
_RS_POINTER, _RS_THINK, _RS_COPY_GATE, _RS_INDEX, _RS_ENGRAM, _RS_SUMMARIES = (
    256, 512, 1024, 2048, 4096, 8192)
# A proposal depends on the text and the weights, nothing else: the decoder
# never sees the user's records, so the same sentence against the same
# checkpoint is the same answer, and the answer costs about 200ms to produce.
# The cache is keyed on the checkpoint's own mtime and size so a retrained
# model cannot answer from the previous model's memory. REBAR_DECODE_CACHE=0
# turns it off; the default holds the phrasings a person actually repeats.
_CACHE = OrderedDict()
_CACHE_MAX = int(os.environ.get("REBAR_DECODE_CACHE", "512") or 0)
_STATS = {"hits": 0, "misses": 0}


def _lru_get(cache, key, default=None):
    """Fetch from an OrderedDict LRU, marking the key as recently used."""
    if key not in cache:
        return default
    cache.move_to_end(key)
    return cache[key]


def _lru_put(cache, key, value, maxsize):
    """Insert into an OrderedDict LRU, evicting the coldest entry.

    A maxsize of 0 disables the cache: the old code cleared the whole dict at
    capacity, which threw away every hot key because one new answer arrived.
    """
    if not maxsize or maxsize <= 0:
        return
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > maxsize:
        cache.popitem(last=False)

# Decode score (needle-style, simplified): the geometric mean of the picked
# bytes' probabilities over the last fresh decode. A score, not a calibrated
# confidence - needle pairs a learned head with decode probability; here the
# copy gate and doorman still judge the words, and this only ranks proposals
# by how surely the model chose them. None after a cache hit (no fresh
# forward ran) or a batched decode (which does not pick byte by byte here).
_LOGPROBS = []
_LAST_CONF = None
# Narration (REBAR_NARRATE=1): per-byte decision trace of the most recent
# decode, as a JSON-ready dict (organ/narrate.to_dict), or an
# {"available": False, "reason": ...} stub when the serving path cannot
# produce one (rust backend, no pointer head, index-checkpoint path).
# Cached beside _CACHE by the same key so a repeated query narrates
# identically to how it was judged.
_LAST_TRACE = None
_TRACE_CACHE = OrderedDict()
_TRACE_MAX = int(os.environ.get("REBAR_TRACE_CACHE", "512") or 0)
window_provider = None  # deployment hook: fn(trained_window) -> window
# The profile record of the model currently loaded: window, trained flag,
# checkpoint and dump. Health reads it so the number a caller set and the
# number the decoder runs cannot drift apart in the report.
_LAST_WINDOW_PROFILE = None
_LOAD_LOCK = threading.Lock()
_DECODE_LOCK = threading.RLock()   # an index checkpoint mutates per decode
_TORCH_READY = False
_TORCH_SAVED_THREADS = None


def _configure_torch(torch):
    """Apply the serving thread budget once per process.

    A batch-1 byte decode is a chain of tiny matvecs: one intra-op thread
    measured faster than the default pool, whose synchronization costs more
    than the arithmetic returns at this size. REBAR_TORCH_THREADS overrides
    it, and the batched path (decode_many) can ask for more with
    REBAR_TORCH_BATCH_THREADS.
    """
    global _TORCH_READY, _TORCH_SAVED_THREADS
    if _TORCH_READY:
        return
    try:
        # Remember the pool torch was built with: the batched forward is the
        # regime that uses it, so decode_many restores it for its chunks.
        _TORCH_SAVED_THREADS = int(torch.get_num_threads())
        n = int(os.environ.get("REBAR_TORCH_THREADS", "1") or 1)
        torch.set_num_threads(max(1, n))
    except Exception:
        pass
    _TORCH_READY = True


@contextmanager
def _batch_threads(torch):
    """Use the wide pool for the batched forward, then restore the serving one.

    One intra-op thread is the batch-1 setting; the padded multi-row forward
    in _decode_chunk is exactly the regime where the pool pays (measured here
    at 20x or more per row against the same forwards one at a time). The
    single-row calls inside that comparison take the same pool so the two
    regimes are measured on equal terms. REBAR_TORCH_BATCH_THREADS overrides
    it; the default is the pool torch had before serving pinned it.
    """
    prev = None
    try:
        want = int(os.environ.get("REBAR_TORCH_BATCH_THREADS", "0") or 0)
        if want <= 0:
            want = _TORCH_SAVED_THREADS or 0
        if want > 0 and want != torch.get_num_threads():
            prev = torch.get_num_threads()
            torch.set_num_threads(max(1, want))
        yield
    finally:
        if prev is not None:
            torch.set_num_threads(prev)


def _infer(torch):
    """inference_mode where this torch has it, no_grad otherwise.

    inference_mode drops view/version bookkeeping no_grad keeps, which is the
    right trade for a decode whose tensors never escape. Callers that hand
    tensors to a later phase (narration) keep no_grad.
    """
    fn = getattr(torch, "inference_mode", None)
    return fn() if fn is not None else torch.no_grad()


def _pointer_path():
    """Where a promotion records which checkpoint serves.

    Same resolution as distill.py, so one file decides and both readers agree.
    """
    env = os.environ.get("REBAR_DATA_ROOT", "").strip()
    if env:
        return os.path.join(env, "intent_ckpt.json")
    td = os.environ.get("REBAR_TOOL_DATA", "").strip()
    if td:
        return os.path.join(td, "intent_ckpt.json")
    repo_data = os.path.join(PARENT, "tool_system", "rebartools", "tool_data")
    if os.path.isdir(repo_data):
        return os.path.join(repo_data, "intent_ckpt.json")
    return os.path.join(os.path.expanduser("~"), ".rebar", "data",
                        "intent_ckpt.json")


def _pointer_ckpt():
    """The promoted checkpoint, when the file it names is still there."""
    try:
        with open(_pointer_path()) as fh:
            d = json.load(fh)
    except Exception:
        return None
    ck = str((d or {}).get("ckpt") or "").strip()
    return ck if ck and os.path.exists(ck) else None


def long_ckpt():
    """Default long-context checkpoint: the 8k pointer hybrid.

    Resolution: REBAR_LONG_CKPT env, then long_ckpt.json beside the
    intent pointer, then the built-in 8k hybrid. The intent decoder
    default is unchanged: the hybrid's intent exact measured far
    below the intent arm (0.20 vs 0.86 on val200, 12/12/26)."""
    env = os.environ.get("REBAR_LONG_CKPT", "").strip()
    if env:
        return env
    try:
        p = os.path.join(os.path.dirname(_pointer_path()), "long_ckpt.json")
        with open(p) as fh:
            d = json.load(fh)
        ck = str((d or {}).get("ckpt") or "").strip()
        if ck and os.path.exists(ck):
            return ck
    except Exception:
        pass
    from .paths import LEGACY_LONG_CKPT
    return LEGACY_LONG_CKPT


def _ckpt():
    """Env wins, then the selected window profile, then a promoted pointer.

    The env stays first so a test or a one off run can point anywhere without
    writing state. The profile comes next because selecting "2k attention" is
    also selecting the arm that was trained at 2k: a window is a property of
    the weights, so the two choices cannot be made separately. The pointer is
    how a promotion takes effect at all, and it is also why a rollback needs
    nothing but a second small write.
    """
    env = os.environ.get("REBAR_INTENT_CKPT", "").strip()
    if env:
        return env
    try:
        prof = _window_profiles.attention_profile(fallback=True)
    except _window_profiles.WindowProfileError:
        prof = None
    if prof and prof.get("ckpt"):
        return prof["ckpt"]
    pointed = _pointer_ckpt()
    if pointed:
        return pointed
    from .paths import SHIPPED_INTENT_CKPT as shipped
    if os.path.exists(shipped):
        return shipped
    from .paths import LEGACY_INTENT_CKPT
    return LEGACY_INTENT_CKPT


def _think_cfg():
    """Inference-time thinking, from REBAR_THINK (default off).

    Forms: ``naive:K``, ``damped:K[:anchor]``,
    ``damped_layer:K[:anchor[:lo:hi]]``. Anything malformed raises
    ValueError rather than silently decoding un-thought: a config the
    operator typed wrong must not become a config nobody asked for.
    Returns (mode, steps, anchor, lo, hi); lo/hi None outside layer mode.
    """
    raw = os.environ.get("REBAR_THINK", "").strip()
    if not raw or raw == "off":
        return None
    parts = raw.split(":")
    mode = parts[0]
    if mode not in ("naive", "damped", "damped_layer") or len(parts) < 2:
        raise ValueError("REBAR_THINK=%r: want naive:K | damped:K[:anchor] "
                         "| damped_layer:K[:anchor[:lo:hi]]" % raw)
    steps = int(parts[1])
    anchor = float(parts[2]) if len(parts) > 2 and parts[2] else 0.0
    lo = int(parts[3]) if len(parts) > 3 and parts[3] else None
    hi = int(parts[4]) if len(parts) > 4 and parts[4] else None
    if mode == "naive":
        if steps < 1:
            raise ValueError("REBAR_THINK=%r: steps must be >= 1" % raw)
        return ("naive", steps, 0.0, None, None)
    if steps < 1 or not 0.0 <= anchor <= 1.0:
        raise ValueError("REBAR_THINK=%r: steps >= 1 and 0 <= anchor <= 1" % raw)
    return (mode, steps, anchor, lo, hi)


_META_CACHE = OrderedDict()
_META_MAX = int(os.environ.get("REBAR_META_CACHE", "8") or 8)
# Compatibility aliases: the audit suite resets these by name. They are one
# metadata cache now, so clearing any of them clears the shared entries.
_ARM_THINK = _ARM_CACHE = _V7_CACHE = _META_CACHE


def _meta_key(ckpt):
    """Checkpoint identity for the metadata cache: path, mtime and size."""
    try:
        st = os.stat(ckpt)
        return (ckpt, st.st_mtime_ns, st.st_size)
    except OSError:
        return (ckpt, 0, 0)


def _think_cfg_of(arm):
    """The think tuple recorded in an arm_kw dict, or None."""
    t = arm.get("think") if isinstance(arm, dict) else None
    if isinstance(t, dict) and str(t.get("mode", "off")) != "off":
        try:
            return (str(t["mode"]), int(t.get("steps", 1)),
                    float(t.get("anchor", 0.0)), t.get("lo"), t.get("hi"))
        except Exception:
            return None
    return None


def _meta_from_checkpoint(ck, source="torch"):
    """The metadata dict every arm/flag question is answered from."""
    arm = ck.get("arm_kw") if isinstance(ck, dict) else None
    arm = arm if isinstance(arm, dict) else {}
    has_ix = _index_state_of(ck) is not None
    sd = ck.get("model", {}) if isinstance(ck, dict) else {}
    return {
        "arm": arm,
        "flags": (bool(int(arm.get("pointer_head", 0) or 0)),
                  bool(int(arm.get("trace_format", 0) or 0)), has_ix),
        "is_v7": any(str(k).startswith("copy_gate.") for k in sd),
        "think": _think_cfg_of(arm),
        "summary_tiles": int(arm.get("summary_tiles", 0) or 0),
        "engram": any(str(k).startswith("engram.") for k in sd),
        "source": source,
    }


def _index_state_of(ck):
    """The persistent index a checkpoint carries, under either key.

    "index_state" is what the trainer writes; "index" is the key an older
    writer used. The dump tool reads both, so the metadata record and the
    torch loader must too - otherwise a legacy checkpoint is classified as
    index-less and the index path is silently skipped.
    """
    if not isinstance(ck, dict):
        return None
    state = ck.get("index_state")
    if state is None:
        state = ck.get("index")
    return state if isinstance(state, dict) else None


def _meta_from_sidecar(ckpt):
    """Metadata from the Rust sidecar, or None when it cannot decide.

    Only a sidecar written for exactly this checkpoint and carrying the
    feature block is authoritative: an older dump has no arm features, and
    guessing them would let a stale sidecar pick the backend. The check is
    the same (size, mtime_ns) identity the Rust path already trusts.
    """
    try:
        from . import decoder_rs
    except Exception:
        return None
    meta = decoder_rs.describe(
        ckpt, os.environ.get("REBAR_DECODER_DUMP", "").strip() or None)
    if not isinstance(meta, dict):
        return None
    # The feature block is v3. An older sidecar can carry a partial one, and
    # defaulting its missing engram/summary fields to False would let a
    # feature arm route to Rust without requiring that feature's bit.
    try:
        version = int(meta.get("sidecar_version", 0) or 0)
    except (TypeError, ValueError):
        version = 0
    if version < 3:
        return None
    key = _meta_key(ckpt)
    if meta.get("size") != key[2] or meta.get("mtime_ns") != key[1]:
        return None
    feats = meta.get("features")
    if not isinstance(feats, dict):
        return None
    if not all(k in feats for k in
               ("pointer_head", "trace_format", "copy_gate", "index",
                "engram", "summary_tiles", "think")):
        return None
    # The top-level index field and the feature block are written from the
    # same fact by the dump tool. A sidecar where they disagree was edited or
    # assembled by hand, so it is not authoritative for either answer.
    if "index" in meta and bool(meta["index"]) != bool(feats.get("index")):
        return None
    arm = meta.get("arm") if isinstance(meta.get("arm"), dict) else {}
    return {
        "arm": arm,
        "flags": (bool(feats.get("pointer_head")),
                  bool(feats.get("trace_format")),
                  bool(feats.get("index"))),
        "is_v7": bool(feats.get("copy_gate")),
        "think": _think_cfg_of({"think": feats.get("think")}),
        "summary_tiles": int(arm.get("summary_tiles",
                                    feats.get("summary_tiles", 0)) or 0),
        "engram": bool(feats.get("engram")),
        "source": "sidecar",
    }


def _meta_from_torch(ckpt):
    """Metadata from one weights-only load, or an empty record on failure."""
    try:
        import torch
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    except Exception:
        # A torch import that fails partway can leave a partial module in
        # sys.modules and poison every later import in this process; drop it
        # so _load_now gets its own clean attempt and error.
        _t = sys.modules.get("torch")
        if _t is not None and not hasattr(_t, "Tensor"):
            del sys.modules["torch"]
        return {"arm": {}, "flags": (False, False, False), "is_v7": False,
                "think": None, "summary_tiles": 0, "engram": False,
                "source": "none"}
    return _meta_from_checkpoint(ck)


def _serving():
    """True in the process that answers requests (the API sets REBAR_DECODER).

    Serving has one decoder path: Rust. Torch is the offline reference, kept
    for parity runs and for the suites that compare the two implementations -
    it is not a fallback the service may take silently.
    """
    return os.environ.get("REBAR_DECODER") == "1"


def _torch_parity():
    """True when an offline run explicitly asks for the torch reference."""
    return os.environ.get("REBAR_TORCH_PARITY", "").strip() == "1"


def _torch_allowed():
    """Whether torch may serve here: always offline, only by ask in serving."""
    return not _serving() or _torch_parity()


def _rust_only():
    """True when this process must not import torch at all.

    The operator can pin it, and serving is pinned by policy: a served turn
    that imports torch pays the import and the checkpoint load for arithmetic
    it will not use, which is exactly the cold-start cost the Rust path
    exists to remove.
    """
    return (os.environ.get("REBAR_DECODER_BACKEND", "").strip().lower() == "rust"
            or os.environ.get("REBAR_DECODER_RUST_ONLY", "").strip() == "1"
            or (_serving() and not _torch_parity()))


def _ckpt_meta(ckpt=None):
    """Arm/checkpoint metadata, loaded once per checkpoint identity.

    Every consumer - pointer head, trace format, index state, copy gate,
    think recipe - reads this one record. The Rust sidecar can answer all of
    it, so a Rust-only process never imports torch to decide its backend;
    without a complete sidecar the torch load is the fallback and is still
    shared by every later question.
    """
    ckpt = ckpt or _ckpt()
    key = _meta_key(ckpt)
    hit = _lru_get(_META_CACHE, key)
    if hit is not None:
        return hit
    meta = _meta_from_sidecar(ckpt)
    if meta is None:
        if _rust_only():
            return {"arm": {}, "flags": (False, False, False), "is_v7": False,
                    "think": None, "summary_tiles": 0, "engram": False,
                    "source": "none"}
        meta = _meta_from_torch(ckpt)
    _lru_put(_META_CACHE, key, meta, _META_MAX)
    return meta


def _remember_meta(ckpt, ck):
    """Seed the metadata cache from a checkpoint loaded for its weights."""
    key = _meta_key(ckpt)
    # Overwrite: a failed earlier probe may have recorded an empty entry for
    # this identity, and this load is authoritative.
    _lru_put(_META_CACHE, key, _meta_from_checkpoint(ck), _META_MAX)


def _window_profile():
    """The resolved attention profile for the selected checkpoint.

    The checkpoint's own arm record supplies the trained window; the profile
    layer decides whether the deployment asked for that arm or another trained
    one. An unavailable profile is returned with its error rather than raising
    here, because this is also called while deciding whether a dump is fresh;
    `_load_now` is what refuses it.
    """
    trained = None
    try:
        arm = _ckpt_meta().get("arm") or {}
        if arm.get("window") is not None:
            trained = int(arm["window"])
    except Exception:
        trained = None
    provided = (window_provider(trained)
                if (window_provider and trained is not None) else None)
    return _window_profiles.attention_profile(
        trained=trained, requested=provided, fallback=True)


def _window_key():
    """The profile facts a cached decode or Rust handle must be keyed on."""
    try:
        prof = _window_profile()
        return (int(prof["window"]), bool(prof["trained"]), prof.get("dump"))
    except Exception:
        return None


def _arm_think():
    """The think config recorded on the checkpoint's arm_kw, or None."""
    return _ckpt_meta()["think"]


def _effective_think():
    """Env REBAR_THINK wins; else the arm's recorded config; else None.

    An explicit empty/off env value disables thinking even on a
    think-trained arm: the operator's switch must be able to say no.
    """
    if "REBAR_THINK" in os.environ:
        return _think_cfg()
    return _arm_think()


def _think_key():
    cfg = _effective_think()
    return cfg if cfg else ("off",)


def _trace_env():
    """The process trace switch, as one cache/load identity value."""
    return os.environ.get("REBAR_TRACE", "") == "1"


def _grammar_key():
    """The grammar environment a constrained decode reads, for cache keys.

    _fsm reads these settings (plus the caller's templates), so an
    answer produced under one grammar must never be served under another.
    """
    return (os.environ.get("REBAR_GRAMMAR_TEMPLATES", ""),
            os.environ.get("REBAR_GRAMMAR_SEGMENTED", ""),
            os.environ.get("REBAR_SPAN_INDEX", ""),
            os.environ.get("REBAR_CANONICAL_TEMPLATES", ""),
            os.environ.get("REBAR_CONSTRAIN_TAIL", "0"),
            os.environ.get("REBAR_GRAMMAR_DFA", "1"),
            os.environ.get("REBAR_TRACE_MAX", "0"),
            os.environ.get("REBAR_MAX_CLAUSES", "2"))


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
        # decode()/decode_prompt() materialize one-shot iterables first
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

    An id-keyed generator aliases its own exhausted future: the first decode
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

    The grammar and canonical template files are read on every decode and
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
    p = _ckpt()
    try:
        st = os.stat(p)
        return (p, st.st_mtime_ns, st.st_size)
    except OSError:
        return (p, 0, 0)


def _load_key():
    """Everything _load_now bakes into the model besides the weights.

    The checkpoint identity covers the arm's recorded config, but the think
    config and the trace switch are process state that can change after a
    load. A model kept under the old identity would decode under a recipe
    the operator already turned off (audit find: naive:2 then off kept
    n_passes=2, and SlowStepper refused the whole decode).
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
    through the per-row decode().
    """
    return _ckpt_arm_flags()[2]


def _rust_required_bits():
    """The rb_features capability bits this checkpoint's decode needs.

    Each optional feature the arm uses is one bit: pointer head, think,
    copy gate (only while REBAR_COPYGATE allows it), persistent index,
    engram and summarised carry. A library that does not report a bit
    cannot serve that feature, so backend() keeps the torch path.
    """
    bits = 0
    if _ckpt_has_pointer():
        bits |= _RS_POINTER
    if _effective_think() is not None:
        bits |= _RS_THINK
    if _copygate_on(_ckpt()):
        bits |= _RS_COPY_GATE
    if _ckpt_has_index():
        bits |= _RS_INDEX
    meta = _ckpt_meta()
    if meta.get("engram"):
        bits |= _RS_ENGRAM
    if int(meta.get("summary_tiles", 0) or 0) > 0:
        bits |= _RS_SUMMARIES
    return bits


def _rust_caps():
    """rb_features of the loaded Rust handle, or 0 when it cannot load."""
    st = _rust()
    dec = getattr(st, "dec", None)
    return int(getattr(dec, "features", 0) or 0)


def _apply_rust_config(st):
    """Set the think recipe and feature mask on a Rust handle.

    Called on load and again before every Rust decode: the configuration is
    not part of a snapshot and REBAR_COPYGATE can change between decodes
    without changing the handle's cache key. An older library without the
    setters keeps its defaults, and backend() has already refused any
    feature it cannot serve.
    """
    dec = getattr(st, "dec", None)
    if dec is None:
        return
    set_think = getattr(dec, "set_think", None)
    if set_think is not None:
        set_think(_effective_think())
    set_copygate = getattr(dec, "set_copygate", None)
    caps = int(getattr(dec, "features", 0) or 0)
    if set_copygate is not None and caps & _RS_COPY_GATE:
        set_copygate(os.environ.get("REBAR_COPYGATE", "1") != "0")


def backend():
    """Which arithmetic serves the model: 'rust' or 'torch'.

    Serving is Rust, full stop: decode, prefill and the cold start all run
    through decoder-rs. A pin to torch in the serving process is refused with
    a warning rather than obeyed, and REBAR_TORCH_PARITY=1 is the explicit
    opt-in for an offline comparison only.

    Offline, the old selection is kept so the parity suites can still ask for
    the reference: Rust is chosen when a dump exists that was made from
    exactly this checkpoint AND the library reports every optional feature the
    arm needs (rb_features); otherwise torch serves the reference.
    """
    want = os.environ.get("REBAR_DECODER_BACKEND", "").strip().lower()
    if want == "torch":
        if _torch_allowed():
            return "torch"
        _warn_once(
            "torch_refused",
            "rebar decoder: REBAR_DECODER_BACKEND=torch is not a serving path; "
            "serving Rust (REBAR_TORCH_PARITY=1 is for offline parity only)\n")
        return "rust"
    if want == "rust":
        return "rust"
    if _serving() and not _torch_parity():
        return "rust"
    if _sample_temp() > 0:
        return "torch"   # sampling is torch-only (Best-of-N shadows)
    # A refusal belongs to the checkpoint identity that earned it: after a
    # promotion/rollback the new checkpoint may have a fresh dump, and a
    # process-long False would pin the old answer.
    if _RS is False and _RS_ID == _load_key():
        return "torch"
    need = _rust_required_bits()
    if need:
        caps = _rust_caps()
        if not caps or (need & ~caps):
            return "torch"
    try:
        from . import decoder_rs
    except Exception:
        return "torch"
    try:
        prof = _window_profile()
        dump = prof.get("dump") if prof.get("dump_present") else None
        if need & _RS_INDEX:
            ok = decoder_rs.fresh(_ckpt(), allow_index=True, dump=dump)
        else:
            ok = decoder_rs.fresh(_ckpt(), dump=dump)
        return "rust" if ok else "torch"
    except Exception:
        return "torch"


_RS_ID = None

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
    return os.environ.get("REBAR_COPYGATE", "1") != "0" and _ckpt_is_v7(ckpt)


def _copygate_key():
    """The copy-gate arithmetic a cached answer was produced under.

    REBAR_COPYGATE changes the model's output on a v7 arm, so an answer
    decoded with the gate on must never be served for a decode with it off.
    On an arm without copy-gate weights the switch changes nothing and the
    key stays constant.
    """
    return _copygate_on(_ckpt())


def _rust():
    """The loaded Rust stepper, or None. Keyed by checkpoint identity: a
    promotion/rollback in a long-lived process must not keep serving the
    previous checkpoint's stepper under the new checkpoint's name."""
    global _RS, _RS_ID
    key = _load_key()   # checkpoint, think recipe and trace switch
    if _RS is not None and _RS_ID == key:
        return _RS or None
    try:
        from . import decoder_rs
        # allow_index: the handle's rb_features decides whether this library
        # can serve the index; load() refuses when it cannot.
        prof = _window_profile()
        dump = prof.get("dump") if prof.get("dump_present") else None
        _RS = decoder_rs.load(_ckpt(), allow_index=True, dump=dump) or False
        if _RS:
            _apply_rust_config(_RS)
            loaded = int(_RS.dec.window)
            if loaded != int(prof["window"]) and not os.environ.get(
                    "RB_WINDOW", "").strip():
                # The dump's geometry and the selected profile are two records
                # of one fact. A disagreement is a stale dump or a wrong
                # profile; serving it would report one reach and run another.
                _RS.dec.close()
                raise RuntimeError(
                    "the Rust dump carries window %d, not the selected %d (%s)"
                    % (loaded, prof["window"], prof["profile"]))
    except Exception as e:
        sys.stderr.write("rebar decoder: no rust path (%s)\n" % e)
        _RS = False
    _RS_ID = key
    return _RS or None


def _rust_refusal():
    """Why the Rust path cannot serve right now, or None when it can.

    Loading is allowed here: the callers are the decode path and the warm-up
    thread, never /healthz (which reports the state the warm-up recorded).
    Naming the reason matters more than the boolean: "torch silently served"
    was how a stale dump or a missing feature bit stayed invisible.
    """
    if _sample_temp() > 0:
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
            ok = decoder_rs.fresh(_ckpt(), allow_index=True)
        else:
            ok = decoder_rs.fresh(_ckpt())
    except Exception as e:
        return "the dump check failed: %s" % e
    if not ok:
        return ("no fresh Rust dump for %s (dump_decoder_weights.py writes it)"
                % _ckpt())
    if _rust() is None:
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
    Python pickers must use the same normalizer or one decode reports a
    different confidence depending on which backend served it.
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
    every constrained decode, and re-reading a training module per byte is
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
    block = src.split("CANONICALS = [", 1)[1].split("\n]", 1)[0]
    templates = re.findall(r'\("([^"]+)"', block)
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
    """The grammar a constrained decode steps, or None for a free decode.

    `templates` (the caller's live registry-derived canonical forms,
    plans/rebar-benchmarks.md step 3) wins over the env-file/battery
    defaults: without it a constrained decode can only emit battery
    shapes, forcing new-tool turns into wrong canonicals. The caller
    keeps the list object stable across calls (cache keys fingerprint
    its identity), rebuilding it only when the registry changes.
    """
    if not constrain:
        return None
    span_index = bool(os.environ.get("REBAR_SPAN_INDEX") == "1" and source)
    tail = _tail_mode()
    # Shared determinized DFA by default: the language is identical to the
    # per-decode NFA (grammar_dfa_test compares them) and stepping is a dict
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


def _load():
    """Load the weights once, under a lock.

    The warm-up thread and the first abstain turn can arrive together at boot;
    without this, both build a model and one is thrown away after paying for
    it.
    """
    if _M is not None and _M_ID == _load_key():
        return _M
    with _LOAD_LOCK:
        if _M is not None and _M_ID == _load_key():
            return _M
        return _load_now()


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


def _load_now():
    global _M, _M_ID
    import torch  # lazy: heavy, CPU-only by design
    _configure_torch(torch)
    _ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "eclipse", "src")
    if os.path.isdir(_ecl):
        sys.path.insert(0, _ecl)
    sys.path.insert(0, PARENT)
    from v6 import Rebar6, PersistentIndex
    ckpt = _ckpt()
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    # Every later arm/flag/think question reads this record, so the load that
    # is already paid for also answers them instead of a second one.
    _remember_meta(ckpt, ck)
    _engram_state = {str(k): v for k, v in (ck.get("model") or {}).items()
                     if str(k).startswith("engram.")}
    _engram_geo = None
    if _engram_state:
        # The additive logit engram (research/scripts/engram.py) projects each
        # order straight into the vocabulary; the torch decoder has no output
        # hook for it, so it is refused rather than dropped by strict=False.
        _additive = any(k.startswith("engram.proj.")
                        and len(k.split(".")) > 2
                        and k.split(".")[2].isdigit() for k in _engram_state)
        _engram_geo = None if _additive else _residual_engram_geometry(
            _engram_state)
        if _engram_geo is None:
            raise RuntimeError(
                "checkpoint %s carries engram weights this torch model cannot "
                "load: the residual engram is engram.tables.<i>.weight plus "
                "engram.proj.weight, the additive logit engram (engram.proj."
                "<i>.weight) has no torch hook. Serve an additive one with a "
                "Rust library that reports the engram feature" % ckpt)
    _ix_state = _index_state_of(ck)
    use_ix = _ix_state is not None
    # The window is built in, not tuned later: it sizes the carried keys and
    # the mask. An arm records what it was trained with in arm_kw, and that
    # record is the authority: a profile may select a *different trained arm*,
    # never relabel this one. The deployment hook is kept as an in-process
    # override and goes through the same rules as the environment.
    arm_kw = ck.get("arm_kw") if isinstance(ck.get("arm_kw"), dict) else {}
    trained = int(arm_kw.get("window", 128))
    provided = window_provider(trained) if window_provider else None
    try:
        _profile = _window_profiles.attention_profile(
            trained=trained, requested=provided)
    except _window_profiles.WindowProfileError as why:
        raise RuntimeError("window profile: %s" % why)
    if _profile.get("error"):
        # No quiet narrower arm: a default whose checkpoint or dump is
        # missing is a deployment error, and loading refuses it by name.
        raise RuntimeError("window profile: %s" % _profile["error"])
    window = int(_profile["window"])
    global _LAST_WINDOW_PROFILE
    _LAST_WINDOW_PROFILE = _profile
    if _profile["extrapolated"]:
        sys.stderr.write(
            "rebar decoder: WARNING attention window %d is EXTRAPOLATED - "
            "trained arm is %d (%s); quality is unmeasured\n"
            % (window, trained,
               _window_profiles.profile_name(trained) or trained))
    kw = dict(levels=4, gdn2=True, use_index=use_ix, exact_every=4,
              moe=True, zp=True, window=window)
    for _k in ("levels", "gdn2", "exact_every", "moe", "zp", "tile"):
        if _k in arm_kw:
            kw[_k] = arm_kw[_k]
    if int(arm_kw.get("pointer_head", 0) or 0):
        # The pointer head must be built or load_state_dict(strict=False)
        # silently drops ptr_* and serving runs trunk-only -- the trained
        # hybrid's copy path never fired behind this loader (audit find).
        kw["pointer_head"] = 1
    _is_v7 = any(str(k).startswith("copy_gate.") for k in ck.get("model", {}))
    if _is_v7:
        from v7 import Rebar7
        m = Rebar7(d=int(arm_kw.get("d", 128)), layers=int(arm_kw.get("layers", 8)), **kw)
    else:
        m = Rebar6(d=int(arm_kw.get("d", 128)), layers=int(arm_kw.get("layers", 8)), **kw)
    # Geometry lives on the model, not in the constructor: set_geometry
    # assigns carry/win_kv/copy/summary after build, so a loader that only
    # restored the pointer arm's two numbers silently served every other
    # arm at the 128 default (audit find: a 16k carry loaded as 128).
    if arm_kw.get("carry"):
        m.carry = int(arm_kw["carry"])
    if arm_kw.get("win_kv"):
        m.win_kv = int(arm_kw["win_kv"])
    _copy_ngram = int(arm_kw.get("copy_ngram", 0) or 0)
    if _copy_ngram > 0:
        # Rebar6 builds copy_beta only when its constructor was told the
        # n-gram width; the loader was not, so the parameter would be
        # dropped as unexpected and the copy path would never fire.
        m.copy_ngram = _copy_ngram
        if not hasattr(m, "copy_beta"):
            m.copy_beta = torch.nn.Parameter(torch.tensor(30.0))
    if arm_kw.get("sink_tiles") is not None:
        m.sink_tiles = int(arm_kw["sink_tiles"])
    _summary_tiles = int(arm_kw.get("summary_tiles", 0) or 0)
    _summary_rate = int(arm_kw.get("summary_rate", 2) or 2)
    _summary_rates = arm_kw.get("summary_rates")
    if isinstance(_summary_rates, str):
        _summary_rates = [int(r) for r in _summary_rates.split(",") if r.strip()]
    _summary_rates = [int(r) for r in (_summary_rates or [])]
    _has_summary_w = any(str(k).startswith("summary_conv.")
                        for k in ck.get("model", {}))
    if _has_summary_w and _summary_tiles <= 0:
        # strict=False would report these as unexpected and move on, and
        # the carry would truncate where the checkpoint summarized.
        raise RuntimeError(
            "checkpoint %s carries summary_conv weights but arm_kw has no "
            "summary_tiles: refusing to load a summarised carry as a "
            "truncating one" % ckpt)
    if _summary_tiles > 0:
        # The compressor is a module on the model, so it must exist before
        # load_state_dict or its weights are dropped as unexpected keys.
        from v6 import SummaryConv
        _heads = max(1, int(getattr(m.blocks[0], "h", 1) or 1))
        _hd = int(m.d) // _heads
        if _hd <= 0:
            raise RuntimeError("summary geometry needs a per-head width, "
                               "got d=%r heads=%r" % (m.d, _heads))
        m.summary_tiles = _summary_tiles
        m.summary_rate = _summary_rate
        m.summary_rates = sorted(set(_summary_rates))
        m.summary_conv = SummaryConv(_hd, _summary_rate,
                                     rates=_summary_rates or None)
        if not _has_summary_w:
            sys.stderr.write(
                "rebar decoder: arm records %d summary slots but %s has no "
                "summary_conv weights; the compressor starts cold\n"
                % (_summary_tiles, ckpt))
    # An arm written before geometry was recorded in arm_kw still states its
    # window. The bank is then the window itself: keeping the model default
    # (128) would build a mask that promises bytes the bank does not hold.
    if not arm_kw.get("carry") and int(getattr(m, "carry", 0) or 0) < window:
        m.carry = window
    if not arm_kw.get("win_kv") and int(getattr(m, "win_kv", 0) or 0) < window:
        m.win_kv = window
    # The reach is what the mask can actually span: the carried bank plus what
    # the summarised slots stand in for. Asking for more window than that is
    # not a wider model, it is the same model with a mask promising bytes the
    # bank does not hold. An explicitly allowed extrapolation widens the bank
    # and stays labelled untrained; anything else is refused.
    _reach = (int(getattr(m, "carry", window) or 0)
              + int(getattr(m, "summary_tiles", 0) or 0)
              * int(getattr(m, "summary_rate", 2) or 2))
    if _reach < window:
        if _profile["extrapolated"]:
            m.carry = window
            m.win_kv = window
            _reach = window
            sys.stderr.write(
                "rebar decoder: WARNING widening the bank to %d for the "
                "extrapolated window; the arm was trained at %d\n"
                % (window, trained))
        else:
            raise RuntimeError(
                "checkpoint %s records window %d but its bank reaches only %d "
                "(carry %s + %s summary slots x rate %s); refusing to build a "
                "mask that promises bytes it cannot hold"
                % (ckpt, window, _reach, getattr(m, "carry", None),
                   getattr(m, "summary_tiles", 0),
                   getattr(m, "summary_rate", 2)))
    m.trace_format = bool(int(arm_kw.get("trace_format", 0) or 0)) \
        or _trace_env()
    if _engram_geo is not None:
        if "engram.gate" not in _engram_state:
            # The module's gate starts at zero, so strict=False would leave
            # the trained prior attached but multiplied by zero: present,
            # active and silent. The Rust loader refuses the same shape.
            raise RuntimeError(
                "checkpoint %s carries residual engram tables and projection "
                "but no engram.gate: refusing to load it with a zero gate"
                % ckpt)
        _known = {"engram.proj.weight", "engram.gate"}
        _stray = [k for k in _engram_state
                  if k not in _known
                  and not (k.startswith("engram.tables.")
                           and k.endswith(".weight"))]
        if _stray:
            # strict=False would take the tables and projection and drop the
            # rest without a word; name what cannot be carried instead.
            raise RuntimeError(
                "checkpoint %s carries engram tensors that are not the "
                "residual engram's tables/proj/gate: %s"
                % (ckpt, ", ".join(sorted(_stray)[:5])))
        # The engram is a module on the model, so it must exist before
        # load_state_dict or its weights are dropped as unexpected keys.
        # Active from the start: the checkpoint's own gate decides how much it
        # contributes, and an inactive engram would ignore the trained prior.
        _orders = _engram_orders(ckpt, arm_kw.get("engram_orders"),
                                 _engram_geo["tables"])
        m.engram = _engram_class()(
            d=_engram_geo["d"], orders=_orders, dim=_engram_geo["dim"],
            bits=_engram_geo["bits"])
        m.engram._active = True
    m.load_state_dict(ck["model"], strict=False)
    _tcfg = _effective_think()   # env, else the arm's recorded config
    if _tcfg is not None:
        _mode, _steps, _anchor, _lo, _hi = _tcfg
        m.think_mode = _mode
        m.think_steps = _steps
        m.think_anchor = _anchor
        if _mode == "naive":
            m.n_passes = _steps
        if _lo is not None:
            m.think_lo = _lo
        if _hi is not None:
            m.think_hi = _hi
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    pidx = None
    base_state = None
    if use_ix:
        # index-model ckpt: the session model trained with the skill ships
        # with it; a decode mutates it, so each request resets to the
        # trained state first.
        pidx = PersistentIndex(table_bits=18, d=128, device="cpu")
        _ix = _ix_state
        pidx.table = _ix["table"].clone()
        pidx.seen = _ix["seen"].clone()
        # fp/pos/age ride along since the audit fix; older checkpoints
        # lack them - their entries then never fingerprint-hit, which
        # degrades to index-less rather than matching wrongly.
        if "fp" in _ix:
            pidx.fp = _ix["fp"].clone()
        if "pos" in _ix:
            pidx.pos = _ix["pos"].clone()
        if "age" in _ix:
            pidx.age = _ix["age"].clone()
        base_state = (pidx.table.clone(), pidx.seen.clone(),
                      pidx.fp.clone(), pidx.pos.clone(), pidx.age.clone())
    _M = (m, torch, pidx, base_state)
    _M_ID = _load_key()
    return _M


def _pick(torch, lg, fsm):
    pick = _pick_raw(torch, lg, fsm)
    _LOGPROBS.append(_masked_logprob(torch, lg, pick, fsm))
    return pick


def _masked_logprob(torch, lg, pick, fsm):
    """Log-softmax of `pick` over the same entries the picker allowed.

    rb_step_pick normalizes over its mask, so the torch reference must too:
    otherwise the same decode reports a different confidence depending on the
    backend that served it. No allowed entry (an exhausted grammar that the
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


def _sample_temp():
    try:
        return max(0.0, float(os.environ.get("REBAR_DECODE_TEMP", "0") or 0))
    except ValueError:
        return 0.0


def _pick_raw(torch, lg, fsm):
    """Argmax over the grammar-allowed bytes; termination (EOT/newline) is
    only offered where the FSM sits at a template end, so a constrained
    decode can never emit a malformed or truncated proposal. Plain argmax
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
    temp = _sample_temp()
    if temp > 0:
        probs = torch.softmax(masked.float() / temp, dim=-1)
        return int(torch.multinomial(probs, 1).item())
    return int(masked.argmax())


def accepts(text):
    """Whether a request is short enough to be the decoder's business.

    One predicate rather than an inline comparison, so the ceiling can be gated
    at its boundary without loading a model to find out where the boundary is.
    MAX_TEXT is a byte ceiling (it bounds what the model can see), so the
    comparison is over UTF-8 bytes: a character count lets a short emoji
    string through at four bytes per character.
    """
    if not text:
        return False
    raw = text if isinstance(text, (bytes, bytearray)) \
        else text.encode("utf-8", "replace")
    return len(raw) <= MAX_TEXT


def _narrate_on():
    return os.environ.get("REBAR_NARRATE", "0") == "1"


def _narrate_begin():
    """Recorder for one traced decode, or an unavailable stub.

    Hooks on the pointer modules plus a wrapper on _pick (under the
    decode lock, so the patch is private to this decode) capture the
    actual generation steps -- including grammar masking -- rather than
    a re-run that might diverge from what was served.
    """
    if backend() == "rust":
        return {"stub": {"available": False,
                         "reason": "rust backend: no per-byte internals"}}
    try:
        m = _load()[0]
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


def decode(text, max_new=200, constrain=None, templates=None, on_token=None):
    """text -> canonical command ('' when the model proposes nothing).

    Trace-trained checkpoints emit the model's derivation steps before
    the canonical ('tool shopping | item milk >> add milk to my shopping
    list'); the proposal is the tail after the last ' >> ' marker. A
    plain-target checkpoint emits no marker, so the whole line is the
    proposal - both formats work with this one parser.

    constrain (or env REBAR_CONSTRAIN=0 for free-form; default on) decodes
    under the canonical
    grammar (grammar.py): every byte is masked to template-legal
    continuations. Plain-target checkpoints only - a trace-trained model
    would be blocked from emitting its trace prefix."""
    global _LAST_CONF, _LAST_TRACE
    text = text.strip()
    if not accepts(text):
        return ""
    templates = _templates_once(templates)
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    narrate = _narrate_on()
    if not narrate:
        _LAST_TRACE = None
    temp = _sample_temp()
    # A sampled decode is deliberately not cached: the answer is one draw
    # from a distribution, and returning the previous draw is how
    # Best-of-N / self-consistency collapses to a single sample (audit
    # find). Greedy decodes keep the cache.
    stochastic = temp > 0
    key = (text, bool(constrain), int(max_new), _ckpt_id(), _think_key(),
           _templates_key(templates), temp, narrate, _grammar_key(),
           _trace_env(), _copygate_key())
    hit = _MISSING if stochastic else _lru_get(_CACHE, key, _MISSING)
    if not stochastic and hit is not _MISSING \
            and (not narrate or _lru_get(_TRACE_CACHE, key) is not None):
        _STATS["hits"] += 1
        raw, _LAST_CONF = hit
        _LAST_TRACE = _lru_get(_TRACE_CACHE, key) if narrate else None
        if on_token is not None:
            on_token(raw)
        return raw
    if not stochastic and hit is not _MISSING:
        _CACHE.pop(key, None)
    _STATS["misses"] += 1
    with _DECODE_LOCK:
        # a caller that waited may have won
        hit = _MISSING if stochastic else _lru_get(_CACHE, key, _MISSING)
        if not stochastic and hit is not _MISSING \
                and (not narrate or _lru_get(_TRACE_CACHE, key) is not None):
            _STATS["hits"] += 1
            _LAST_CONF = hit[1]
            _LAST_TRACE = _lru_get(_TRACE_CACHE, key) if narrate else None
            if on_token is not None:
                on_token(hit[0])
            return hit[0]
        if not stochastic and hit is not _MISSING:
            _CACHE.pop(key, None)
        # Templates kwarg only when supplied: _decode replacements with
        # the older fixed signature (test fakes) must keep working.
        _nstate = _narrate_begin() if _narrate_on() else None
        try:
            if templates is not None or on_token is not None:
                raw = _decode(text, max_new, constrain, templates=templates,
                              emit=on_token)
            else:
                raw = _decode(text, max_new, constrain)
        finally:
            _prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
            _LAST_TRACE = _narrate_end(_nstate, _prompt)
        _LAST_CONF = (math.exp(sum(_LOGPROBS) / len(_LOGPROBS))
                        if _LOGPROBS else None)
        if _LAST_TRACE is not None and not stochastic:
            _lru_put(_TRACE_CACHE, key, _LAST_TRACE, _TRACE_MAX)
        if not stochastic:
            _lru_put(_CACHE, key, (raw, _LAST_CONF), _CACHE_MAX)
        return raw


def decode_prompt(prompt_ids, max_new=200, constrain=None, templates=None,
                  on_token=None):
    """Decode from a pre-built prompt (organ.render.build_prompt).

    Same contract as decode() (cache, lock, proposal tail parsing,
    confidence recording) over an explicit prompt: the schema-
    conditioned v2 path. The user-text ceiling does not apply (the
    prompt carries rendered specs); a hard 8192-byte prompt cap keeps
    prompt+answer inside any window this organ was built with."""
    global _LAST_CONF, _LAST_TRACE
    if _narrate_on():
        _LAST_TRACE = {"available": False,
                       "reason": "decode_prompt path not traced (v1)"}
    else:
        _LAST_TRACE = None
    prompt_ids = list(prompt_ids)
    if not prompt_ids or len(prompt_ids) > 8192:
        return ""
    templates = _templates_once(templates)
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    temp = _sample_temp()
    stochastic = temp > 0
    key = (("prompt", tuple(prompt_ids)), bool(constrain), int(max_new),
           _ckpt_id(), _think_key(), _templates_key(templates), temp,
           _grammar_key(), _trace_env(), _copygate_key())
    hit = _MISSING if stochastic else _lru_get(_CACHE, key, _MISSING)
    if not stochastic and hit is not _MISSING:
        _STATS["hits"] += 1
        _LAST_CONF = hit[1]
        if on_token is not None:
            on_token(hit[0])
        return hit[0]
    _STATS["misses"] += 1
    with _DECODE_LOCK:
        hit = _MISSING if stochastic else _lru_get(_CACHE, key, _MISSING)
        if not stochastic and hit is not _MISSING:
            _STATS["hits"] += 1
            _LAST_CONF = hit[1]
            if on_token is not None:
                on_token(hit[0])
            return hit[0]
        if templates is not None or on_token is not None:
            raw = _decode("", max_new, constrain, prompt_ids=prompt_ids,
                          templates=templates, emit=on_token)
        else:
            raw = _decode("", max_new, constrain, prompt_ids=prompt_ids)
        _LAST_CONF = (math.exp(sum(_LOGPROBS) / len(_LOGPROBS))
                      if _LOGPROBS else None)
        if not stochastic:
            _lru_put(_CACHE, key, (raw, _LAST_CONF), _CACHE_MAX)
        return raw


# Shared-prefix accounting for decode_prompts: how often a prefix was
# prefilled, how many prompts restored it, and how many had to fall back to a
# full prefill. Cumulative; a caller reads the delta around one batch.
_PREFIX_STATS = {"prefix_prefills": 0, "reused": 0, "fallbacks": 0,
                 "cache_hits": 0, "cache_puts": 0}


def prefix_stats():
    """The shared-prefix counters (see _PREFIX_STATS)."""
    return dict(_PREFIX_STATS)


_PREFIX_CACHE = None
_PREFIX_CACHE_KEY = None


def _prefix_cache():
    """The process-wide persistent prefix cache, or None.

    Off unless REBAR_PREFIX_CACHE_DIR names a directory.
    The checkpoint identity is part of the fingerprint, so a promoted arm
    never reads the previous arm's pages. Rust-only: a cache needs the Rust
    stepper, and a cache that cannot be opened is a warning and a fallback to
    plain prefill, never a failed turn.
    """
    global _PREFIX_CACHE, _PREFIX_CACHE_KEY
    path = (os.environ.get("REBAR_PREFIX_CACHE_DIR") or "").strip()
    if not path or path == "0":
        return None
    ident = _load_key()
    try:
        max_bytes = int(os.environ.get("REBAR_PREFIX_CACHE_BYTES", "67108864"))
        max_disk = int(os.environ.get("REBAR_PREFIX_CACHE_DISK_BYTES",
                                     "1073741824"))
    except ValueError:
        max_bytes, max_disk = 64 << 20, 1 << 30
    key = (path, ident, max_bytes, max_disk)
    if _PREFIX_CACHE is not None and _PREFIX_CACHE_KEY == key:
        return _PREFIX_CACHE
    if _PREFIX_CACHE is not None:
        try:
            _PREFIX_CACHE.close()
        except Exception:
            pass
    _PREFIX_CACHE, _PREFIX_CACHE_KEY = None, key
    st = _rust()
    if st is None:
        return None
    from organ import decoder_rs
    try:
        _PREFIX_CACHE = decoder_rs.PrefixCache(
            st.dec, directory=path,
            fingerprint="%s:%s:%s" % (ident[0], ident[1], ident[2]),
            max_bytes=max_bytes, max_disk_bytes=max_disk)
    except Exception as e:
        sys.stderr.write(
            "rebar decoder: prefix cache unavailable (%s)\n" % e)
        return None
    return _PREFIX_CACHE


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
            os.environ.get("REBAR_SCOPE", "decode"))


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
    cache = _prefix_cache()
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


def decode_prompts(prompt_ids_list, max_new=200, constrain=None,
                   templates=None, on_token=None, tenant=None):
    """Decode several prompts that share a prefix, prefilling it once.

    The proposals are byte-identical to calling decode_prompt on each prompt:
    the shared prefix is prefilled once, snapshotted, and restored before
    every tail. Falls back to a full prefill per prompt when the library has
    no snapshot support or a restore is refused. Unlike decode_prompt this
    does not consult the answer cache for the batch; a one-prompt batch is
    handed to decode_prompt so the cache contract there is unchanged.
    """
    global _LAST_CONF, _LAST_TRACE
    prompts = [list(p) for p in prompt_ids_list]
    if not prompts:
        return []
    _LAST_TRACE = ({"available": False,
                    "reason": "decode_prompt path not traced (v1)"}
                   if _narrate_on() else None)
    valid = [i for i, p in enumerate(prompts) if p and len(p) <= 8192]
    out = [""] * len(prompts)
    if not valid:
        return out
    templates = _templates_once(templates)
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    if len(valid) == 1:
        i = valid[0]
        out[i] = decode_prompt(prompts[i], max_new=max_new,
                               constrain=constrain, templates=templates,
                               on_token=on_token)
        return out
    with _DECODE_LOCK:
        st = _rust() if backend() == "rust" else None
        raws = None
        if st is not None and st.can_pick and st.can_snapshot:
            try:
                _apply_rust_config(st)
                raws = _decode_prompt_group(
                    st, [prompts[i] for i in valid], max_new, constrain,
                    templates, on_token, tenant)
            except Exception as e:
                sys.stderr.write(
                    "rebar decoder: shared-prefix decode failed, "
                    "falling back (%s)\n" % e)
                raws = None
        if raws is None:
            raws = [_decode("", max_new, constrain, prompt_ids=prompts[i],
                            templates=templates, emit=on_token)
                    for i in valid]
        for i, raw in zip(valid, raws):
            out[i] = raw
        _LAST_CONF = (math.exp(sum(_LOGPROBS) / len(_LOGPROBS))
                      if _LOGPROBS else None)
    return out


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
    samples. Honors the same 120-byte ceiling as decode(); holds
    _DECODE_LOCK like every other decode.
    """
    text = text.strip()
    if not accepts(text):
        return []
    if _effective_think() is not None:
        # SlowStepper refuses think sub-steps (kvcache.py); dropping them
        # here would sample a different distribution than decode() serves.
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
        rust = backend() == "rust" and not _ckpt_has_index() \
            and not _ckpt_is_v7(_ckpt())
        if rust:
            st = _rust()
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
        m, torch, _pidx, base_state = _load()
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


def last_confidence():
    """Decode score of the most recent decode() in this process: the
    geometric mean of its picked bytes' probabilities (restored from the
    cache on a hit, so a repeated query is judged identically), or None
    after a batched decode. Measured on intent val (10/12/26): accuracy
    rises monotonically with the score (0.90->10%, 0.98->65%, 0.999+->100%);
    a ranking score, not a calibrated probability of correctness."""
    return _LAST_CONF


def last_trace():
    """Narration dict of the most recent decode() (see _LAST_TRACE), or
    None when narration was off / nothing decoded yet."""
    return _LAST_TRACE


_BY_DEVICE = OrderedDict()
_BY_DEVICE_MAX = int(os.environ.get("REBAR_DEVICE_CACHE", "2") or 2)


def _model_on(device):
    """The model this process decodes with on `device`, private per device.

    Not the model `_load()` hands out: that one is shared with the single-row
    path, whose loop builds cpu tensors, so moving it would turn a speedup into a
    device mismatch somewhere else at a later call.
    """
    if device in ("", "cpu", None):
        m, torch, pidx, base_state = _load()
        return m, torch, base_state
    _key = (device, _load_key())   # a think/trace toggle is a different model
    hit = _lru_get(_BY_DEVICE, _key)
    if hit is not None:
        return hit
    import copy
    m, torch, pidx, base_state = _load()
    if base_state is not None:
        raise NotImplementedError(
            "a batched decode of an index checkpoint would share one mutable "
            "index table across every row in the batch; use decode()")
    copy_of = copy.deepcopy(m).to(device)
    copy_of.eval()
    hit = (copy_of, torch, base_state)
    _lru_put(_BY_DEVICE, _key, hit, _BY_DEVICE_MAX)
    return hit


def decode_many(texts, max_new=200, constrain=None, batch=32, device=None,
                templates=None):
    """texts -> proposals, several rows per forward pass.

    Same contract as decode() - same parser, same stop bytes, same cache, same
    refusal of text over the ceiling - and the same answer byte for byte. What
    changes is the regime. decode() gives the model one row at a time, and at one
    row this checkpoint measured 0.9x the cpu on a gpu
    (training/device_batch_test.py), because a 3.08 M model cannot fill a card
    from a single request under 120 bytes. Rows share the forward pass instead.

    Padding is what makes that safe: a causal model's logits at position p read
    only positions <= p, so a longer row's trailing bytes cannot reach a shorter
    row's cursor. That is checked rather than assumed - batch_decode_test.py
    compares the emitted tokens against decode() row by row, and padding a batch
    is the one thing here that could be silently wrong.

    device=None keeps the shared cpu model; "cuda" takes the private copy
    _model_on describes. A batched decode does not make a slow stepper fast, it
    makes the per-row python overhead shared, which is where this audit's cost
    is: ~30 decode steps at batch 1 per row.

    An index checkpoint falls back to per-row decode(): the batched forward
    would run trunk-only and look right (and off cpu it refuses, because one
    mutable index table cannot be shared across rows), while decode() resets
    the trained state and passes the index per row.
    """
    # The batched forward is the trunk only: no trace hand-off, no sampling,
    # no persistent index, no pointer/think/copy/summary/engram machinery.
    # Per-row decode() carries all of them, so anything the Rust path cannot
    # serve is answered one row at a time rather than by a batched forward
    # that would silently drop the feature.
    device = (device if device is not None
              else os.environ.get("REBAR_DECODER_DEVICE", "") or "cpu")
    cpu = device in ("", "cpu", None)
    need = _rust_required_bits()
    if _ckpt_is_trace() or _sample_temp() > 0 or _ckpt_has_index() \
            or (need and (backend() != "rust" or not cpu)):
        return [decode(t, max_new=max_new, constrain=constrain,
                       templates=templates) for t in texts]
    if cpu and backend() == "rust":
        # The Rust stepper is incremental: it carries the prefix instead of
        # re-forwarding the padded row per byte. Per-row Rust decode is
        # therefore the same bytes decode() serves and the fast regime for
        # this checkpoint (the torch chunk path measured 0.06x it), so the
        # batch machinery is only for the torch fallback.
        return [decode(t, max_new=max_new, constrain=constrain,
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
    globals()["_LAST_CONF"] = None
    m, torch, _ = _model_on(device)
    step = max(1, int(batch))
    with _DECODE_LOCK:
        for at in range(0, len(work), step):
            chunk = work[at:at + step]
            got = _decode_chunk(m, torch, [t for _, t, _ in chunk], max_new,
                                constrain, device, templates=templates)
            for (i, _, key), proposal in zip(chunk, got):
                out[i] = proposal
                _lru_put(_CACHE, key, (proposal, None), _CACHE_MAX)
    return out


def _decode_chunk(m, torch, texts, max_new, constrain, device,
                  templates=None):
    """Greedy decode of up to `batch` rows in lockstep, right padded.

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
    with _batch_threads(torch), _infer(torch):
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


def _keep_mask(fsm):
    """The allowed-byte mask `_pick_np_raw` would apply, or None for free decode.

    One rule, two consumers: the Python picker and the native rb_step_pick, so
    constrained decode cannot drift between the two backends. An exhausted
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


def _trace_handoff(fsm, trace):
    """The grammar as the trace hand-off sees it, for a decode loop to step.

    A trace-trained arm emits a free derivation, then `` >> ``, then the
    command the constrained grammar describes. Applying the grammar from the
    first byte masks the derivation away (measured: the same prompt decoded to
    ``none`` through the Rust loop while torch produced the command), so the
    grammar stays off until the marker, and the marker's own bytes are never
    stepped into it. `now()` is the grammar to pick with; `note(nxt)` feeds one
    picked byte and returns whether that byte was in the tail, i.e. whether the
    grammar steps on it. The ordering that matters lives in one function
    instead of being repeated per backend.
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


def _decode_rust(st, prompt, fsm, max_new, emit=None, trace=False):
    """The Rust decode loop: chunk, then one pick per generated byte.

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
    try:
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
        if sink is not None:
            sink.close()
    return _proposal(out)


_RUST_PROMPT_MAX = 8192   # the port's documented prompt ceiling


def _rust_prompt_limit(st):
    """The longest prompt the Rust path may prefill.

    The port's documented ceiling is 8192 bytes (`decode_prompt` refuses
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
            emit=None):
    """One pass through the model. decode() holds the contract and the cache."""
    _LOGPROBS.clear()
    fsm = _fsm(constrain, templates, source=text)
    prompt = (list(prompt_ids) if prompt_ids is not None
              else [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX))
    if backend() == "rust":
        st = _rust()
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
                # chunk that resets the decode state.
                _apply_rust_config(st)
                return _decode_rust(st, prompt, fsm, max_new, emit=emit,
                                     trace=_ckpt_is_trace())
            except Exception as e:
                if not _torch_allowed():
                    # Serving does not fall back: a Rust failure is a failure
                    # to report, not a reason to import torch behind it.
                    raise
                sys.stderr.write(
                    "rebar decoder: the rust path failed, falling back (%s)\n"
                    % e)
        elif not _torch_allowed():
            raise RuntimeError(
                "the Rust decoder cannot serve this turn: %s"
                % (_rust_refusal() or "decoder-rs is not loaded"))
    m, torch, pidx, base_state = _load()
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
    # a plain decode's tensors never escape and inference_mode is safe.
    with (_infer(torch) if not _narrate_on() else torch.no_grad()):
        if base_state is None and _effective_think() is None:
            # weights-only doctrine: constant-cost windowed decode. The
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
            # index-model checkpoint: the index mutates per decode, and the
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
    return _proposal(out)


def available():
    return os.path.exists(_ckpt())


def runnable():
    """Whether this process can actually run the model.

    available() answers "the weights are on disk". This answers "and this
    process can use them": the Rust path needs its library and a dump made from
    this checkpoint, the torch path needs torch. A caller that reports a tier
    should ask this rather than infer the answer from a path.
    """
    if not available():
        return False
    if backend() == "rust":
        return _rust() is not None
    if not _torch_allowed():
        return False
    try:
        import torch  # noqa: F401  (the same lazy import _load_now makes)
    except Exception:
        return False
    return True


def warm():
    """Load the weights and decode one sentence before anyone asks.

    A cold service otherwise pays for the load inside the first user's
    question, which is longer than a client's patience. Which load that is
    depends on the backend: the Rust path maps its library and its dump, the
    torch path imports torch and builds the model. Warming the wrong one is how
    a 44 MB deployment becomes a 564 MB one, so the torch load happens only
    when the torch path is the one that will answer.
    """
    if os.environ.get("REBAR_DECODER") != "1":
        return None
    t0 = time.time()
    try:
        if backend() == "rust":
            if _rust() is None:
                reason = _rust_refusal() or "decoder-rs is not loaded"
                if _rust_only():
                    sys.stderr.write(
                        "rebar decoder warm: no Rust path (%s)\n" % reason)
                    return None
                _load()
        else:
            if _rust_only():
                return None
            _load()
        decode("add milk to my shopping list")
    except Exception as e:
        sys.stderr.write("rebar decoder warm failed: %s\n" % e)
        return None
    return round((time.time() - t0) * 1000.0, 1)


def stats():
    """Cache and load counters, for /metrics and for the doctor.

    The window block is the point of the profile work: a deployment can set a
    number, and only the loaded artifact can say which reach is really
    running. `windowMatch` is stated here rather than left to a reader
    comparing `windowProfile.window` with `loadedWindow`.
    """
    prof = _LAST_WINDOW_PROFILE
    if prof is None:
        try:
            prof = _window_profiles.attention_profile(fallback=False)
        except Exception:
            prof = None
    try:
        doc = _window_profiles.document_profile()
    except Exception:
        doc = None
    loaded = None
    try:
        if _RS:
            loaded = int(_RS.dec.window)
        else:
            # _M is the loaded bundle (model, torch, index, index state), not
            # the model itself; reading .window off the tuple reported 0.
            model = _M[0] if isinstance(_M, tuple) else _M
            if model is not None:
                loaded = int(getattr(model, "window", 0) or 0)
    except Exception:
        loaded = None
    out = {"loaded": _M is not None or bool(_RS), "size": len(_CACHE),
           "max": _CACHE_MAX, "hits": _STATS["hits"],
           "misses": _STATS["misses"], "ckpt": _ckpt(),
           "backend": backend(), "serving": _serving(),
           "torch_allowed": _torch_allowed(),
           "rust_loaded": bool(_RS),
           "windowProfile": prof,
           "docWindow": doc,
           "loadedWindow": loaded}
    if prof is not None and loaded is not None:
        out["windowMatch"] = loaded == int(prof["window"])
    return out
