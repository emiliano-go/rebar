"""Compatibility shim: every name is re-exported from its submodule."""
import os as _os
import sys as _sys
try:
    from .decoder_meta import EOT as EOT  # noqa: F401
    from .decoder_meta import HERE as HERE  # noqa: F401
    from .decoder_meta import MAX_TEXT as MAX_TEXT  # noqa: F401
    from .decoder_meta import OrderedDict as OrderedDict  # noqa: F401
    from .decoder_meta import PARENT as PARENT  # noqa: F401
    from .decoder_meta import TOOL_PREFIX as TOOL_PREFIX  # noqa: F401
    from .decoder_meta import _ARM_CACHE as _ARM_CACHE  # noqa: F401
    from .decoder_meta import _ARM_THINK as _ARM_THINK  # noqa: F401
    from .decoder_meta import _CACHE as _CACHE  # noqa: F401
    from .decoder_meta import _CACHE_MAX as _CACHE_MAX  # noqa: F401
    from .decoder_meta import _DECODE_LOCK as _DECODE_LOCK  # noqa: F401
    from .decoder_meta import _LOAD_LOCK as _LOAD_LOCK  # noqa: F401
    from .decoder_meta import _LOGPROBS as _LOGPROBS  # noqa: F401
    from .decoder_meta import _META_CACHE as _META_CACHE  # noqa: F401
    from .decoder_meta import _META_MAX as _META_MAX  # noqa: F401
    from .decoder_meta import _MISSING as _MISSING  # noqa: F401
    from .decoder_meta import _RS_COPY_GATE as _RS_COPY_GATE  # noqa: F401
    from .decoder_meta import _RS_ENGRAM as _RS_ENGRAM  # noqa: F401
    from .decoder_meta import _RS_INDEX as _RS_INDEX  # noqa: F401
    from .decoder_meta import _RS_POINTER as _RS_POINTER  # noqa: F401
    from .decoder_meta import _RS_SUMMARIES as _RS_SUMMARIES  # noqa: F401
    from .decoder_meta import _RS_THINK as _RS_THINK  # noqa: F401
    from .decoder_meta import _STATS as _STATS  # noqa: F401
    from .decoder_meta import _TRACE_CACHE as _TRACE_CACHE  # noqa: F401
    from .decoder_meta import _TRACE_MAX as _TRACE_MAX  # noqa: F401
    from .decoder_meta import _V7_CACHE as _V7_CACHE  # noqa: F401
    from .decoder_meta import _arm_think as _arm_think  # noqa: F401
    from .decoder_meta import _ckpt as _ckpt  # noqa: F401
    from .decoder_meta import _ckpt_meta as _ckpt_meta  # noqa: F401
    from .decoder_meta import _effective_think as _effective_think  # noqa: F401
    from .decoder_meta import _grammar_key as _grammar_key  # noqa: F401
    from .decoder_meta import _index_state_of as _index_state_of  # noqa: F401
    from .decoder_meta import _infer as _infer  # noqa: F401
    from .decoder_meta import _lru_get as _lru_get  # noqa: F401
    from .decoder_meta import _lru_put as _lru_put  # noqa: F401
    from .decoder_meta import _max_text as _max_text  # noqa: F401
    from .decoder_meta import _meta_from_checkpoint as _meta_from_checkpoint  # noqa: F401
    from .decoder_meta import _meta_from_sidecar as _meta_from_sidecar  # noqa: F401
    from .decoder_meta import _meta_from_torch as _meta_from_torch  # noqa: F401
    from .decoder_meta import _meta_key as _meta_key  # noqa: F401
    from .decoder_meta import _pointer_ckpt as _pointer_ckpt  # noqa: F401
    from .decoder_meta import _pointer_path as _pointer_path  # noqa: F401
    from .decoder_meta import _remember_meta as _remember_meta  # noqa: F401
    from .decoder_meta import _rust_only as _rust_only  # noqa: F401
    from .decoder_meta import _serving as _serving  # noqa: F401
    from .decoder_meta import _think_cfg as _think_cfg  # noqa: F401
    from .decoder_meta import _think_cfg_of as _think_cfg_of  # noqa: F401
    from .decoder_meta import _think_key as _think_key  # noqa: F401
    from .decoder_meta import _torch_allowed as _torch_allowed  # noqa: F401
    from .decoder_meta import _torch_parity as _torch_parity  # noqa: F401
    from .decoder_meta import _trace_env as _trace_env  # noqa: F401
    from .decoder_meta import _window_key as _window_key  # noqa: F401
    from .decoder_meta import _window_profile as _window_profile  # noqa: F401
    from .decoder_meta import _window_profiles as _window_profiles  # noqa: F401
    from .decoder_meta import codecs as codecs  # noqa: F401
    from .decoder_meta import contextmanager as contextmanager  # noqa: F401
    from .decoder_meta import json as json  # noqa: F401
    from .decoder_meta import long_ckpt as long_ckpt  # noqa: F401
    from .decoder_meta import math as math  # noqa: F401
    from .decoder_meta import os as os  # noqa: F401
    from .decoder_meta import sys as sys  # noqa: F401
    from .decoder_meta import threading as threading  # noqa: F401
    from .decoder_meta import time as time  # noqa: F401
    from .decoder_meta import window_provider as window_provider  # noqa: F401
    from .decoder_ckpt import _JSON_CACHE as _JSON_CACHE  # noqa: F401
    from .decoder_ckpt import _JSON_MAX as _JSON_MAX  # noqa: F401
    from .decoder_ckpt import _UTF8Chunks as _UTF8Chunks  # noqa: F401
    from .decoder_ckpt import _WARNED as _WARNED  # noqa: F401
    from .decoder_ckpt import _apply_rust_config as _apply_rust_config  # noqa: F401
    from .decoder_ckpt import _ckpt_arm_flags as _ckpt_arm_flags  # noqa: F401
    from .decoder_ckpt import _ckpt_has_index as _ckpt_has_index  # noqa: F401
    from .decoder_ckpt import _ckpt_has_pointer as _ckpt_has_pointer  # noqa: F401
    from .decoder_ckpt import _ckpt_id as _ckpt_id  # noqa: F401
    from .decoder_ckpt import _ckpt_is_trace as _ckpt_is_trace  # noqa: F401
    from .decoder_ckpt import _ckpt_is_v7 as _ckpt_is_v7  # noqa: F401
    from .decoder_ckpt import _copygate_key as _copygate_key  # noqa: F401
    from .decoder_ckpt import _copygate_on as _copygate_on  # noqa: F401
    from .decoder_ckpt import _engram_class as _engram_class  # noqa: F401
    from .decoder_ckpt import _engram_orders as _engram_orders  # noqa: F401
    from .decoder_ckpt import _fsm as _fsm  # noqa: F401
    from .decoder_ckpt import _json_cached as _json_cached  # noqa: F401
    from .decoder_ckpt import _keep_mask as _keep_mask  # noqa: F401
    from .decoder_ckpt import _load_key as _load_key  # noqa: F401
    from .decoder_ckpt import _note_np as _note_np  # noqa: F401
    from .decoder_ckpt import _pick_np as _pick_np  # noqa: F401
    from .decoder_ckpt import _pick_np_raw as _pick_np_raw  # noqa: F401
    from .decoder_ckpt import _proposal as _proposal  # noqa: F401
    from .decoder_ckpt import _residual_engram_geometry as _residual_engram_geometry  # noqa: F401
    from .decoder_ckpt import _rust_caps as _rust_caps  # noqa: F401
    from .decoder_ckpt import _rust_refusal as _rust_refusal  # noqa: F401
    from .decoder_ckpt import _rust_required_bits as _rust_required_bits  # noqa: F401
    from .decoder_ckpt import _sample_temp as _sample_temp  # noqa: F401
    from .decoder_ckpt import _tail_fsm as _tail_fsm  # noqa: F401
    from .decoder_ckpt import _tail_mode as _tail_mode  # noqa: F401
    from .decoder_ckpt import _templates_key as _templates_key  # noqa: F401
    from .decoder_ckpt import _templates_once as _templates_once  # noqa: F401
    from .decoder_ckpt import _trace_max as _trace_max  # noqa: F401
    from .decoder_ckpt import _warn_once as _warn_once  # noqa: F401
    from .decoder_ckpt import battery_templates as battery_templates  # noqa: F401
    from .decoder_ckpt import rust_reason as rust_reason  # noqa: F401
    from .decoder_rust import _PREFIX_STATS as _PREFIX_STATS  # noqa: F401
    from .decoder_rust import _RUST_PROMPT_MAX as _RUST_PROMPT_MAX  # noqa: F401
    from .decoder_rust import _decode as _decode  # noqa: F401
    from .decoder_rust import _decode_rust as _decode_rust  # noqa: F401
    from .decoder_rust import _masked_logprob as _masked_logprob  # noqa: F401
    from .decoder_rust import _narrate_begin as _narrate_begin  # noqa: F401
    from .decoder_rust import _narrate_end as _narrate_end  # noqa: F401
    from .decoder_rust import _narrate_on as _narrate_on  # noqa: F401
    from .decoder_rust import _pick as _pick  # noqa: F401
    from .decoder_rust import _pick_raw as _pick_raw  # noqa: F401
    from .decoder_rust import _rust_prompt_limit as _rust_prompt_limit  # noqa: F401
    from .decoder_rust import _trace_handoff as _trace_handoff  # noqa: F401
    from .decoder_rust import accepts as accepts  # noqa: F401
    from .decoder_rust import prefix_stats as prefix_stats  # noqa: F401
    from .decoder_decode import _BY_DEVICE as _BY_DEVICE  # noqa: F401
    from .decoder_decode import _BY_DEVICE_MAX as _BY_DEVICE_MAX  # noqa: F401
    from .decoder_decode import _MASK_TABLES as _MASK_TABLES  # noqa: F401
    from .decoder_decode import _common_prefix_len as _common_prefix_len  # noqa: F401
    from .decoder_decode import _decode_chunk as _decode_chunk  # noqa: F401
    from .decoder_decode import _decode_prompt_group as _decode_prompt_group  # noqa: F401
    from .decoder_decode import _model_on as _model_on  # noqa: F401
    from .decoder_decode import _prefix_tenant as _prefix_tenant  # noqa: F401
    from .decoder_decode import _rust_mask_table as _rust_mask_table  # noqa: F401
    from .decoder_decode import available as available  # noqa: F401
    from .decoder_decode import decode_many as decode_many  # noqa: F401
    from .decoder_decode import runnable as runnable  # noqa: F401
    from .decoder_decode import sample_decode as sample_decode  # noqa: F401
    from .decoder_decode import warm as warm  # noqa: F401
except ImportError:  # loaded flat (script/test path)
    from decoder_meta import EOT as EOT  # noqa: F401
    from decoder_meta import HERE as HERE  # noqa: F401
    from decoder_meta import MAX_TEXT as MAX_TEXT  # noqa: F401
    from decoder_meta import OrderedDict as OrderedDict  # noqa: F401
    from decoder_meta import PARENT as PARENT  # noqa: F401
    from decoder_meta import TOOL_PREFIX as TOOL_PREFIX  # noqa: F401
    from decoder_meta import _ARM_CACHE as _ARM_CACHE  # noqa: F401
    from decoder_meta import _ARM_THINK as _ARM_THINK  # noqa: F401
    from decoder_meta import _CACHE as _CACHE  # noqa: F401
    from decoder_meta import _CACHE_MAX as _CACHE_MAX  # noqa: F401
    from decoder_meta import _DECODE_LOCK as _DECODE_LOCK  # noqa: F401
    from decoder_meta import _LOAD_LOCK as _LOAD_LOCK  # noqa: F401
    from decoder_meta import _LOGPROBS as _LOGPROBS  # noqa: F401
    from decoder_meta import _META_CACHE as _META_CACHE  # noqa: F401
    from decoder_meta import _META_MAX as _META_MAX  # noqa: F401
    from decoder_meta import _MISSING as _MISSING  # noqa: F401
    from decoder_meta import _RS_COPY_GATE as _RS_COPY_GATE  # noqa: F401
    from decoder_meta import _RS_ENGRAM as _RS_ENGRAM  # noqa: F401
    from decoder_meta import _RS_INDEX as _RS_INDEX  # noqa: F401
    from decoder_meta import _RS_POINTER as _RS_POINTER  # noqa: F401
    from decoder_meta import _RS_SUMMARIES as _RS_SUMMARIES  # noqa: F401
    from decoder_meta import _RS_THINK as _RS_THINK  # noqa: F401
    from decoder_meta import _STATS as _STATS  # noqa: F401
    from decoder_meta import _TRACE_CACHE as _TRACE_CACHE  # noqa: F401
    from decoder_meta import _TRACE_MAX as _TRACE_MAX  # noqa: F401
    from decoder_meta import _V7_CACHE as _V7_CACHE  # noqa: F401
    from decoder_meta import _arm_think as _arm_think  # noqa: F401
    from decoder_meta import _ckpt as _ckpt  # noqa: F401
    from decoder_meta import _ckpt_meta as _ckpt_meta  # noqa: F401
    from decoder_meta import _effective_think as _effective_think  # noqa: F401
    from decoder_meta import _grammar_key as _grammar_key  # noqa: F401
    from decoder_meta import _index_state_of as _index_state_of  # noqa: F401
    from decoder_meta import _infer as _infer  # noqa: F401
    from decoder_meta import _lru_get as _lru_get  # noqa: F401
    from decoder_meta import _lru_put as _lru_put  # noqa: F401
    from decoder_meta import _max_text as _max_text  # noqa: F401
    from decoder_meta import _meta_from_checkpoint as _meta_from_checkpoint  # noqa: F401
    from decoder_meta import _meta_from_sidecar as _meta_from_sidecar  # noqa: F401
    from decoder_meta import _meta_from_torch as _meta_from_torch  # noqa: F401
    from decoder_meta import _meta_key as _meta_key  # noqa: F401
    from decoder_meta import _pointer_ckpt as _pointer_ckpt  # noqa: F401
    from decoder_meta import _pointer_path as _pointer_path  # noqa: F401
    from decoder_meta import _remember_meta as _remember_meta  # noqa: F401
    from decoder_meta import _rust_only as _rust_only  # noqa: F401
    from decoder_meta import _serving as _serving  # noqa: F401
    from decoder_meta import _think_cfg as _think_cfg  # noqa: F401
    from decoder_meta import _think_cfg_of as _think_cfg_of  # noqa: F401
    from decoder_meta import _think_key as _think_key  # noqa: F401
    from decoder_meta import _torch_allowed as _torch_allowed  # noqa: F401
    from decoder_meta import _torch_parity as _torch_parity  # noqa: F401
    from decoder_meta import _trace_env as _trace_env  # noqa: F401
    from decoder_meta import _window_key as _window_key  # noqa: F401
    from decoder_meta import _window_profile as _window_profile  # noqa: F401
    from decoder_meta import _window_profiles as _window_profiles  # noqa: F401
    from decoder_meta import codecs as codecs  # noqa: F401
    from decoder_meta import contextmanager as contextmanager  # noqa: F401
    from decoder_meta import json as json  # noqa: F401
    from decoder_meta import long_ckpt as long_ckpt  # noqa: F401
    from decoder_meta import math as math  # noqa: F401
    from decoder_meta import os as os  # noqa: F401
    from decoder_meta import sys as sys  # noqa: F401
    from decoder_meta import threading as threading  # noqa: F401
    from decoder_meta import time as time  # noqa: F401
    from decoder_meta import window_provider as window_provider  # noqa: F401
    from decoder_ckpt import _JSON_CACHE as _JSON_CACHE  # noqa: F401
    from decoder_ckpt import _JSON_MAX as _JSON_MAX  # noqa: F401
    from decoder_ckpt import _UTF8Chunks as _UTF8Chunks  # noqa: F401
    from decoder_ckpt import _WARNED as _WARNED  # noqa: F401
    from decoder_ckpt import _apply_rust_config as _apply_rust_config  # noqa: F401
    from decoder_ckpt import _ckpt_arm_flags as _ckpt_arm_flags  # noqa: F401
    from decoder_ckpt import _ckpt_has_index as _ckpt_has_index  # noqa: F401
    from decoder_ckpt import _ckpt_has_pointer as _ckpt_has_pointer  # noqa: F401
    from decoder_ckpt import _ckpt_id as _ckpt_id  # noqa: F401
    from decoder_ckpt import _ckpt_is_trace as _ckpt_is_trace  # noqa: F401
    from decoder_ckpt import _ckpt_is_v7 as _ckpt_is_v7  # noqa: F401
    from decoder_ckpt import _copygate_key as _copygate_key  # noqa: F401
    from decoder_ckpt import _copygate_on as _copygate_on  # noqa: F401
    from decoder_ckpt import _engram_class as _engram_class  # noqa: F401
    from decoder_ckpt import _engram_orders as _engram_orders  # noqa: F401
    from decoder_ckpt import _fsm as _fsm  # noqa: F401
    from decoder_ckpt import _json_cached as _json_cached  # noqa: F401
    from decoder_ckpt import _keep_mask as _keep_mask  # noqa: F401
    from decoder_ckpt import _load_key as _load_key  # noqa: F401
    from decoder_ckpt import _note_np as _note_np  # noqa: F401
    from decoder_ckpt import _pick_np as _pick_np  # noqa: F401
    from decoder_ckpt import _pick_np_raw as _pick_np_raw  # noqa: F401
    from decoder_ckpt import _proposal as _proposal  # noqa: F401
    from decoder_ckpt import _residual_engram_geometry as _residual_engram_geometry  # noqa: F401
    from decoder_ckpt import _rust_caps as _rust_caps  # noqa: F401
    from decoder_ckpt import _rust_refusal as _rust_refusal  # noqa: F401
    from decoder_ckpt import _rust_required_bits as _rust_required_bits  # noqa: F401
    from decoder_ckpt import _sample_temp as _sample_temp  # noqa: F401
    from decoder_ckpt import _tail_fsm as _tail_fsm  # noqa: F401
    from decoder_ckpt import _tail_mode as _tail_mode  # noqa: F401
    from decoder_ckpt import _templates_key as _templates_key  # noqa: F401
    from decoder_ckpt import _templates_once as _templates_once  # noqa: F401
    from decoder_ckpt import _trace_max as _trace_max  # noqa: F401
    from decoder_ckpt import _warn_once as _warn_once  # noqa: F401
    from decoder_ckpt import battery_templates as battery_templates  # noqa: F401
    from decoder_ckpt import rust_reason as rust_reason  # noqa: F401
    from decoder_rust import _PREFIX_STATS as _PREFIX_STATS  # noqa: F401
    from decoder_rust import _RUST_PROMPT_MAX as _RUST_PROMPT_MAX  # noqa: F401
    from decoder_rust import _decode as _decode  # noqa: F401
    from decoder_rust import _decode_rust as _decode_rust  # noqa: F401
    from decoder_rust import _masked_logprob as _masked_logprob  # noqa: F401
    from decoder_rust import _narrate_begin as _narrate_begin  # noqa: F401
    from decoder_rust import _narrate_end as _narrate_end  # noqa: F401
    from decoder_rust import _narrate_on as _narrate_on  # noqa: F401
    from decoder_rust import _pick as _pick  # noqa: F401
    from decoder_rust import _pick_raw as _pick_raw  # noqa: F401
    from decoder_rust import _rust_prompt_limit as _rust_prompt_limit  # noqa: F401
    from decoder_rust import _trace_handoff as _trace_handoff  # noqa: F401
    from decoder_rust import accepts as accepts  # noqa: F401
    from decoder_rust import prefix_stats as prefix_stats  # noqa: F401
    from decoder_decode import _BY_DEVICE as _BY_DEVICE  # noqa: F401
    from decoder_decode import _BY_DEVICE_MAX as _BY_DEVICE_MAX  # noqa: F401
    from decoder_decode import _MASK_TABLES as _MASK_TABLES  # noqa: F401
    from decoder_decode import _common_prefix_len as _common_prefix_len  # noqa: F401
    from decoder_decode import _decode_chunk as _decode_chunk  # noqa: F401
    from decoder_decode import _decode_prompt_group as _decode_prompt_group  # noqa: F401
    from decoder_decode import _model_on as _model_on  # noqa: F401
    from decoder_decode import _prefix_tenant as _prefix_tenant  # noqa: F401
    from decoder_decode import _rust_mask_table as _rust_mask_table  # noqa: F401
    from decoder_decode import available as available  # noqa: F401
    from decoder_decode import decode_many as decode_many  # noqa: F401
    from decoder_decode import runnable as runnable  # noqa: F401
    from decoder_decode import sample_decode as sample_decode  # noqa: F401
    from decoder_decode import warm as warm  # noqa: F401

_M = None

_M_ID = None

_RS = None      # the loaded rust stepper, or False once it has been refused

_LAST_CONF = None

_LAST_TRACE = None

_LAST_WINDOW_PROFILE = None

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
    # The n-gram copy path builds its learned strength in the constructor, so
    # the arm's width is told there rather than grafted on after the model is
    # built (a parameter added later would be dropped by load_state_dict).
    _copy_ngram = int(arm_kw.get("copy_ngram", 0) or 0)
    kw = dict(levels=4, gdn2=True, use_index=use_ix, exact_every=4,
              moe=True, zp=True, window=window, copy_ngram=_copy_ngram)
    for _k in ("levels", "gdn2", "exact_every", "moe", "zp", "tile"):
        if _k in arm_kw:
            kw[_k] = arm_kw[_k]
    if int(arm_kw.get("pointer_head", 0) or 0):
        # The pointer head must be built or load_state_dict(strict=False)
        # silently drops ptr_* and serving runs trunk-only -- the trained
        # hybrid's copy path never fired behind this loader (audit find).
        kw["pointer_head"] = 1
    _is_v7 = any(str(k).startswith("copy_gate.") for k in ck.get("model", {}))
    # Heads are geometry too: d=256 with the default four heads is a different
    # head_dim than the eight the arm trained with, and the q/k norms then
    # refuse the load. Absent from the record means the shipped four.
    _heads = int(arm_kw.get("heads", 4))
    if _is_v7:
        from v7 import Rebar7
        m = Rebar7(d=int(arm_kw.get("d", 128)), layers=int(arm_kw.get("layers", 8)),
                   heads=_heads, **kw)
    else:
        m = Rebar6(d=int(arm_kw.get("d", 128)), layers=int(arm_kw.get("layers", 8)),
                   heads=_heads, **kw)
    # Geometry lives on the model, not in the constructor: set_geometry
    # assigns carry/win_kv/copy/summary after build, so a loader that only
    # restored the pointer arm's two numbers silently served every other
    # arm at the 128 default (audit find: a 16k carry loaded as 128).
    if arm_kw.get("carry"):
        m.carry = int(arm_kw["carry"])
    if arm_kw.get("win_kv"):
        m.win_kv = int(arm_kw["win_kv"])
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
        pidx = PersistentIndex(table_bits=18, d=int(getattr(m, "d", 128)),
                               device="cpu")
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

def _fused_key(fused):
    """Cache identity of a fused context: its fingerprint and live modes.

    The fused context changes what a hop may propose while the text and the
    templates stay the same, so it has to be part of the answer cache key.
    Without it the second hop of a chain reads the first hop's cached bytes.
    The configuration that also changes the bytes for the same context is
    part of the key too: the embedding position, strict narrowing, and the
    adapter (its name, gain and checkpoint identity). A context fingerprint
    alone would serve a decode made with different rows or a different
    prompt layout.
    """
    if fused is None:
        return ()
    try:
        from . import fused_decode, fusion_adapter
        adapter = fusion_adapter.get()
        ckpt = getattr(adapter, "path", "") or ""
        try:
            stat = os.stat(ckpt) if ckpt else None
            ckpt_id = (ckpt, stat.st_mtime_ns, stat.st_size) if stat else ckpt
        except OSError:
            ckpt_id = ckpt
        return (fused.fingerprint(), tuple(sorted(fused_decode.modes())),
                bool(fused_decode.strict()),
                (os.environ.get("REBAR_FUSION_AT") or "head").strip().lower(),
                adapter.name, fusion_adapter.gain(), ckpt_id)
    except Exception:
        # A key that cannot be built must never equal a real one: the empty
        # pair was a value a real context could also produce.
        return ("fusion-key-error",)


def _fusion_begin():
    """Clear the fused-decode trace at the start of one decode.

    The trace is per decode (and per session); without a reset a turn that
    fuses nothing would report the previous turn's verdict. Imported here
    rather than at module scope so the flat-import path the suites use keeps
    working.
    """
    try:
        from . import fused_decode as _fd
    except ImportError:  # loaded flat (script/test path)
        import fused_decode as _fd
    _fd.begin()


def decode(text, max_new=200, constrain=None, templates=None, on_token=None,
           fused=None, retrieve=None, max_hops=None):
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
    would be blocked from emitting its trace prefix.

    ``retrieve`` (with ``fused``) turns on the per-hop path
    (organ/fused_decode.py, mode "hops"): each hop decodes over the context
    grown so far, the grounded value bridges the next query, and spent
    sources are excluded. No retrieve keeps the one-shot call byte-identical.
    """
    global _LAST_CONF, _LAST_TRACE
    text = text.strip()
    # One decode owns one fusion verdict: without this, a turn that fuses
    # nothing would report the previous turn's trace (another session's,
    # in a shared process).
    _fusion_begin()
    if not accepts(text):
        return ""
    templates = _templates_once(templates)
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    if fused is not None and retrieve is not None:
        from . import fused_decode as _fd
        if _fd.on("hops"):
            def _hop_decode(c):
                # Grammar conditioning per hop: the context grown so far
                # narrows the slots it already carries a grounded value for,
                # so the next step reads new evidence instead of re-guessing
                # a value the organ already computed.
                tmpls = (_fd.value_templates(templates, c)
                         if templates and _fd.on("grammar") else templates)
                return decode(text, max_new=max_new, constrain=constrain,
                              templates=tmpls, fused=c)
            return _fd.run_hops(_hop_decode, fused, retrieve,
                                max_hops=max_hops, emit=on_token)
    fkey = _fused_key(fused)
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
           _trace_env(), _copygate_key(), fkey)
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
                if fused is None:
                    raw = _decode(text, max_new, constrain,
                                  templates=templates, emit=on_token)
                else:
                    raw = _decode(text, max_new, constrain,
                                  templates=templates, emit=on_token,
                                  fused=fused)
            elif fused is None:
                raw = _decode(text, max_new, constrain)
            else:
                raw = _decode(text, max_new, constrain, fused=fused)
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
                  on_token=None, fused=None, retrieve=None, max_hops=None):
    """Decode from a pre-built prompt (organ.render.build_prompt).

    Same contract as decode() (cache, lock, proposal tail parsing,
    confidence recording) over an explicit prompt: the schema-
    conditioned v2 path. The user-text ceiling does not apply (the
    prompt carries rendered specs); a hard 8192-byte prompt cap keeps
    prompt+answer inside any window this organ was built with.

    ``retrieve`` (with ``fused``) runs the per-hop chain first (mode
    "hops"): each hop is a decode over the context grown so far, and the
    final proposal is the answer. Without it the call is the one-shot
    decode it always was."""
    global _LAST_CONF, _LAST_TRACE
    _fusion_begin()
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
    if fused is not None and retrieve is not None:
        from . import fused_decode as _fd
        if _fd.on("hops"):
            def _hop_decode(c):
                tmpls = (_fd.value_templates(templates, c)
                         if templates and _fd.on("grammar") else templates)
                return decode_prompt(prompt_ids, max_new=max_new,
                                     constrain=constrain, templates=tmpls,
                                     fused=c)
            return _fd.run_hops(_hop_decode, fused, retrieve,
                                max_hops=max_hops, emit=on_token)
    fkey = _fused_key(fused)
    temp = _sample_temp()
    stochastic = temp > 0
    key = (("prompt", tuple(prompt_ids)), bool(constrain), int(max_new),
           _ckpt_id(), _think_key(), _templates_key(templates), temp,
           _grammar_key(), _trace_env(), _copygate_key(), fkey)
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
            if fused is None:
                raw = _decode("", max_new, constrain, prompt_ids=prompt_ids,
                              templates=templates, emit=on_token)
            else:
                raw = _decode("", max_new, constrain, prompt_ids=prompt_ids,
                              templates=templates, emit=on_token, fused=fused)
        elif fused is None:
            raw = _decode("", max_new, constrain, prompt_ids=prompt_ids)
        else:
            raw = _decode("", max_new, constrain, prompt_ids=prompt_ids,
                          fused=fused)
        _LAST_CONF = (math.exp(sum(_LOGPROBS) / len(_LOGPROBS))
                      if _LOGPROBS else None)
        if not stochastic:
            _lru_put(_CACHE, key, (raw, _LAST_CONF), _CACHE_MAX)
        return raw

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


def last_fusion_trace():
    """The deep-fusion verdict of the last decode (organ/fused_decode.py)."""
    from . import fused_decode
    return fused_decode.last_trace()
