"""decoder submodule: decoder_meta (split of decoder.py)."""
try:
    from . import decoder as _dec
except ImportError:  # loaded flat
    import decoder as _dec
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

_MISSING = object()

_RS_POINTER, _RS_THINK, _RS_COPY_GATE, _RS_INDEX, _RS_ENGRAM, _RS_SUMMARIES = (
    256, 512, 1024, 2048, 4096, 8192)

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

_LOGPROBS = []

_TRACE_CACHE = OrderedDict()

_TRACE_MAX = int(os.environ.get("REBAR_TRACE_CACHE", "512") or 0)

window_provider = None  # deployment hook: fn(trained_window) -> window

_LOAD_LOCK = threading.Lock()

_DECODE_LOCK = threading.RLock()   # an index checkpoint mutates per _dec.decode

def _infer(torch):
    """inference_mode where this torch has it, no_grad otherwise.

    inference_mode drops view/version bookkeeping no_grad keeps, which is the
    right trade for a _dec.decode whose tensors never escape. Callers that hand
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
    guessing them would let a stale sidecar pick the _dec.backend. The check is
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
        # so _dec._load_now gets its own clean attempt and error.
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
    it, so a Rust-only process never imports torch to decide its _dec.backend;
    without a complete sidecar the torch load is the fallback and is still
    shared by every later question.
    """
    ckpt = ckpt or _dec._ckpt()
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
    `_dec._load_now` is what refuses it.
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
    """The profile facts a cached _dec.decode or Rust handle must be keyed on."""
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
    cfg = _dec._effective_think()
    return cfg if cfg else ("off",)

def _trace_env():
    """The process trace switch, as one cache/load identity value."""
    return os.environ.get("REBAR_TRACE", "") == "1"

def _grammar_key():
    """The grammar environment a constrained _dec.decode reads, for cache keys.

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

