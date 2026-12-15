"""REBAR intent decoder - inference side (build-order item 2).

Loads the intent-tuned byte model (train_intent.py output) on CPU and maps
messy user text -> a canonical doorman command (or ""). The decoder is a
translator ONLY: tool_ctl replays its proposal through the full deterministic
pipeline (secret scan, routing, validators, confirm gates), so a bad proposal
degrades to the doorman's original refusal and nothing else.

Weights-only doctrine: the model runs WITHOUT the persistent index
(use_index=False both at train and inference time), so the skill survives a
fresh session. Enabled by env REBAR_DECODER=1; checkpoint path REBAR_INTENT_CKPT
(defaults to /data/ornith-byte/rebar8_intent.pt).

Two inferences in the same process cost what one costs. The decoder never sees
the user's records, so a proposal is a function of the text and the weights
alone, and decode() answers a repeat from memory (REBAR_DECODE_CACHE, 512
entries, 0 disables). warm() pays the load at boot instead of inside somebody's
first question.
"""
# rebar layout: the network lives in model/
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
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
# A proposal depends on the text and the weights, nothing else: the decoder
# never sees the user's records, so the same sentence against the same
# checkpoint is the same answer, and the answer costs about 200ms to produce.
# The cache is keyed on the checkpoint's own mtime and size so a retrained
# model cannot answer from the previous model's memory. REBAR_DECODE_CACHE=0
# turns it off; the default holds the phrasings a person actually repeats.
_CACHE = {}
_CACHE_MAX = int(os.environ.get("REBAR_DECODE_CACHE", "512") or 0)
_STATS = {"hits": 0, "misses": 0}

# Decode score (needle-style, simplified): the geometric mean of the picked
# bytes' probabilities over the last fresh decode. A score, not a calibrated
# confidence - needle pairs a learned head with decode probability; here the
# copy gate and doorman still judge the words, and this only ranks proposals
# by how surely the model chose them. None after a cache hit (no fresh
# forward ran) or a batched decode (which does not pick byte by byte here).
_LOGPROBS = []
_LAST_CONF = None
window_provider = None  # deployment hook: fn(trained_window) -> window
_LOAD_LOCK = threading.Lock()
_DECODE_LOCK = threading.RLock()   # an index checkpoint mutates per decode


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
    return "/data/ornith-byte/xctx/s2r8k5/s2r8k5-w8192-step3500.pt"


def _ckpt():
    """Env wins, then a promoted pointer, then the built in default.

    The env stays first so a test or a one off run can point anywhere without
    writing state. The pointer is how a promotion takes effect at all, and it
    is also why a rollback needs nothing but a second small write.
    """
    env = os.environ.get("REBAR_INTENT_CKPT", "").strip()
    if env:
        return env
    return _pointer_ckpt() or "/data/ornith-byte/rebar8_intent.pt"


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


_ARM_THINK = {}


def _arm_think():
    """The think config recorded on the checkpoint's arm_kw, or None.

    One weights-only load per checkpoint identity, cached: reading 12 MB
    of tensors per decode to answer a cache-key question would cost more
    than the decode.
    """
    cid = None
    try:
        cid = _ckpt_id()
    except Exception:
        return None
    if cid in _ARM_THINK:
        return _ARM_THINK[cid]
    cfg = None
    try:
        import torch
        ck = torch.load(_ckpt(), map_location="cpu", weights_only=True)
    except Exception:
        # A torch import that fails partway (e.g. model/compression.py
        # shadowing stdlib compression on py3.14) leaves a partial module
        # in sys.modules and poisons every later import in this process;
        # drop it so _load_now gets its own clean attempt and error.
        _t = sys.modules.get("torch")
        if _t is not None and not hasattr(_t, "Tensor"):
            del sys.modules["torch"]
        _ARM_THINK[cid] = None
        return None
    try:
        t = (ck.get("arm_kw") or {}).get("think")
        if isinstance(t, dict) and str(t.get("mode", "off")) != "off":
            cfg = (str(t["mode"]), int(t.get("steps", 1)),
                   float(t.get("anchor", 0.0)), t.get("lo"), t.get("hi"))
    except Exception:
        cfg = None
    _ARM_THINK[cid] = cfg
    return cfg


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


def _ckpt_id():
    """Checkpoint identity: path plus the file's mtime and size."""
    p = _ckpt()
    try:
        st = os.stat(p)
        return (p, st.st_mtime_ns, st.st_size)
    except OSError:
        return (p, 0, 0)


def backend():
    """Which arithmetic serves the model: 'rust' or 'torch'.

    The Rust path is chosen when a dump exists that was made from exactly this
    checkpoint, because that is the only case where the two are known to answer
    the same thing. REBAR_DECODER_BACKEND=torch pins the old path, and either
    name can force the choice for a comparison.
    """
    want = os.environ.get("REBAR_DECODER_BACKEND", "").strip().lower()
    if want in ("rust", "torch"):
        return want
    if _effective_think() is not None:
        return "torch"   # the rust stepper has no think mode; never silent
    if _RS is False:
        return "torch"
    if _copygate_on(_ckpt()):
        return "torch"
    try:
        from . import decoder_rs
    except Exception:
        return "torch"
    try:
        return "rust" if decoder_rs.fresh(_ckpt()) else "torch"
    except Exception:
        return "torch"


_RS_ID = None
_V7_CACHE = {}


def _ckpt_is_v7(ckpt):
    """True when the checkpoint carries copy_gate.* weights (Rebar7)."""
    try:
        st = os.stat(ckpt)
        key = (ckpt, st.st_mtime_ns, st.st_size)
    except OSError:
        return False
    if key in _V7_CACHE:
        return _V7_CACHE[key]
    try:
        import torch
        _ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        _sd = _ck.get("model", {}) if isinstance(_ck, dict) else {}
        _v7 = any(str(k).startswith("copy_gate.") for k in _sd)
    except Exception:
        _v7 = False
    _V7_CACHE[key] = _v7
    return _v7


def _copygate_on(ckpt):
    return os.environ.get("REBAR_COPYGATE", "1") != "0" and _ckpt_is_v7(ckpt)


def _rust():
    """The loaded Rust stepper, or None. Keyed by checkpoint identity: a
    promotion/rollback in a long-lived process must not keep serving the
    previous checkpoint's stepper under the new checkpoint's name."""
    global _RS, _RS_ID
    cid = _ckpt_id()
    if _RS is not None and _RS_ID == cid:
        return _RS or None
    try:
        from . import decoder_rs
        _RS = decoder_rs.load(_ckpt()) or False
    except Exception as e:
        sys.stderr.write("rebar decoder: no rust path (%s)\n" % e)
        _RS = False
    _RS_ID = cid
    return _RS or None


def _pick_np(lg, fsm):
    best = _pick_np_raw(lg, fsm)
    _note_np(lg, best)
    return best


def _note_np(lg, best):
    top = max(lg)
    _LOGPROBS.append(lg[best] - top
                     - math.log(sum(math.exp(v - top) for v in lg)))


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


_TEMPLATES_CACHE = {}


def battery_templates():
    """The shipped model's canonical templates + 'none', parsed from the
    training-data source (no import: intent_data has heavy side effects;
    the regex reads exactly what the generator trains on). A different
    deployment passes its own templates to Grammar instead."""
    import re
    override = os.environ.get("REBAR_CANONICAL_TEMPLATES", "")
    if override and os.path.exists(override):
        st = os.stat(override)
        key = ("override", os.path.abspath(override), st.st_mtime_ns,
               st.st_size)
        cached = _TEMPLATES_CACHE.get(key)
        if cached is not None:
            return list(cached)
        with open(override) as fh:
            loaded = json.load(fh)
        templates = loaded if isinstance(loaded, list) else loaded.get("templates", [])
        out = list(templates) + ["none"]
        _TEMPLATES_CACHE.clear()
        _TEMPLATES_CACHE[key] = tuple(out)
        return list(out)
    src_path = os.path.join(PARENT, "training", "intent_data.py")
    if not os.path.exists(src_path):
        src_path = os.path.join(PARENT, "intent_data.py")
    st = os.stat(src_path)
    key = ("canonical", os.path.abspath(src_path), st.st_mtime_ns,
           st.st_size)
    cached = _TEMPLATES_CACHE.get(key)
    if cached is not None:
        return list(cached)
    with open(src_path) as fh:
        src = fh.read()
    block = src.split("CANONICALS = [", 1)[1].split("\n]", 1)[0]
    templates = re.findall(r'\("([^"]+)"', block)
    if not templates:
        raise RuntimeError("no canonical templates found in intent_data.py")
    out = templates + ["none"]
    _TEMPLATES_CACHE.clear()
    _TEMPLATES_CACHE[key] = tuple(out)
    return list(out)


def _tail_mode():
    return os.environ.get("REBAR_CONSTRAIN_TAIL", "0") == "1"


def _trace_max():
    try:
        return max(0, int(os.environ.get("REBAR_TRACE_MAX", "0") or 0))
    except (TypeError, ValueError):
        return 0


def _grammar_key():
    """Everything that changes the grammar mask, for decode-cache keys."""
    return (
        os.environ.get("REBAR_CONSTRAIN_TAIL", "0"),
        os.environ.get("REBAR_GRAMMAR_DFA", "0"),
        os.environ.get("REBAR_GRAMMAR_SEGMENTED", "0"),
        os.environ.get("REBAR_TRACE_MAX", "0"),
        os.environ.get("REBAR_MAX_CLAUSES", "2"),
        os.environ.get("REBAR_GRAMMAR_TEMPLATES", ""),
        os.environ.get("REBAR_CANONICAL_TEMPLATES", ""),
    )


def _tail_fsm(tmpls):
    from .grammar import CompoundGrammar, TailGrammar
    try:
        max_clauses = int(os.environ.get("REBAR_MAX_CLAUSES", "2") or 2)
    except (TypeError, ValueError):
        max_clauses = 2
    inner = CompoundGrammar(list(tmpls), max_clauses=max_clauses)
    return TailGrammar(inner, trace_max=_trace_max())


def _fsm(constrain, templates=None):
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
    tail = _tail_mode()
    use_dfa = tail or os.environ.get("REBAR_GRAMMAR_DFA", "0") == "1"
    if templates:
        tmpls = list(templates)
        if tail:
            return _tail_fsm(tmpls)
        if use_dfa:
            from .grammar import TrieGrammar, dfa_for
            return TrieGrammar(dfa_for(tuple(tmpls)))
        from .grammar import Grammar
        fsm = Grammar(tmpls)
        if os.environ.get("REBAR_GRAMMAR_SEGMENTED") == "1":
            from .grammar import SegmentedFsm
            return SegmentedFsm(fsm)
        return fsm
    try:
        from .grammar import Grammar
    except ImportError:  # loaded as a flat module (script mode)
        from grammar import Grammar
    tp = os.environ.get("REBAR_GRAMMAR_TEMPLATES", "")
    loaded = None
    if tp and os.path.exists(tp):
        try:
            with open(tp) as fh:
                loaded = json.load(fh)
        except ValueError:
            loaded = None
    if isinstance(loaded, dict) and "bench" in loaded:
        from .grammar import BenchGrammar
        return BenchGrammar(loaded["bench"])
    tmpls = loaded if loaded else battery_templates()
    if tail:
        return _tail_fsm(tmpls)
    if use_dfa:
        from .grammar import TrieGrammar, dfa_for
        return TrieGrammar(dfa_for(tuple(tmpls)))
    fsm = Grammar(tmpls)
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


def _finalize(out, fsm):
    """Proposal plus the strict-tail rule: a constrained tail that did not
    reach an accepting state (e.g. max_new cut) is rejected as empty."""
    if fsm is not None and getattr(fsm, "strict", False) \
            and not fsm.accepts():
        return ""
    return _proposal(out)


def _load():
    """Load the weights once, under a lock.

    The warm-up thread and the first abstain turn can arrive together at boot;
    without this, both build a model and one is thrown away after paying for
    it.
    """
    if _M is not None and _M_ID == _ckpt_id():
        return _M
    with _LOAD_LOCK:
        if _M is not None and _M_ID == _ckpt_id():
            return _M
        return _load_now()


def _load_now():
    global _M, _M_ID, MAX_TEXT
    import torch  # lazy: heavy, CPU-only by design
    _ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "eclipse", "src")
    if os.path.isdir(_ecl): sys.path.insert(0, _ecl)
    sys.path.insert(0, PARENT)
    from v6 import Rebar6, PersistentIndex
    ckpt = _ckpt()
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    use_ix = "index_state" in ck
    # The window is built in, not tuned later: it sizes the carried keys and
    # the mask. An arm records what it was trained with in arm_kw; the user's
    # setting may ask for more, which is extrapolation and is logged as such.
    arm_kw = ck.get("arm_kw") if isinstance(ck.get("arm_kw"), dict) else {}
    trained = int(arm_kw.get("window", 128))
    # The deployment may inject a window provider (the shipped one wraps
    # system.rebar_window.configured: env + user settings file); the organ
    # itself only knows the trained default.
    window = window_provider(trained) if window_provider else trained
    if "REBAR_DECODER_MAX_TEXT" not in os.environ:
        # a window-trained arm earns its own ceiling (3/4 of window):
        # the shipped 128-window arm keeps the historical 120 cap
        MAX_TEXT = max(120, int(window) * 3 // 4)
    kw = dict(levels=4, gdn2=True, use_index=use_ix, exact_every=4,
              moe=True, zp=True, window=window)
    for _k in ("levels", "gdn2", "exact_every", "moe", "zp", "tile"):
        if _k in arm_kw:
            kw[_k] = arm_kw[_k]
    _is_v7 = any(str(k).startswith("copy_gate.") for k in ck.get("model", {}))
    if _is_v7:
        from v7 import Rebar7
        m = Rebar7(d=int(arm_kw.get("d", 128)), layers=int(arm_kw.get("layers", 8)), **kw)
    else:
        m = Rebar6(d=int(arm_kw.get("d", 128)), layers=int(arm_kw.get("layers", 8)), **kw)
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
        _ix = ck["index_state"]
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
    _M_ID = _ckpt_id()
    return _M


def _pick(torch, lg, fsm):
    pick = _pick_raw(torch, lg, fsm)
    _LOGPROBS.append(float(lg[pick] - torch.logsumexp(lg.float(), dim=-1)))
    return pick


def _pick_raw(torch, lg, fsm):
    """Argmax over the grammar-allowed bytes; termination (EOT/newline) is
    only offered where the FSM sits at a template end, so a constrained
    decode can never emit a malformed or truncated proposal. Plain argmax
    when no FSM is given."""
    if fsm is None:
        return int(lg.argmax())
    allow, term = fsm.allowed()
    if not allow and not term:
        return EOT
    vec = torch.full((lg.shape[-1],), -1e9)
    ids = [c for c in allow if c < lg.shape[-1]]
    if ids:
        vec[ids] = 0.0
    if term:
        vec[10] = 0.0
        vec[EOT] = 0.0
    return int((lg + vec).argmax())


def accepts(text):
    """Whether a request is short enough to be the decoder's business.

    One predicate rather than an inline comparison, so the ceiling can be gated
    at its boundary without loading a model to find out where the boundary is.
    """
    return bool(text) and len(text) <= MAX_TEXT


def decode(text, max_new=200, constrain=None, templates=None):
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
    global _LAST_CONF
    text = text.strip()
    if not accepts(text):
        return ""
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    key = (text, bool(constrain), int(max_new), _ckpt_id(), _think_key(),
           id(templates) if templates else 0, _grammar_key())
    hit = _CACHE.get(key, _MISSING)
    if hit is not _MISSING:
        _STATS["hits"] += 1
        raw, _LAST_CONF = hit
        return raw
    _STATS["misses"] += 1
    with _DECODE_LOCK:
        hit = _CACHE.get(key, _MISSING)   # a caller that waited may have won
        if hit is not _MISSING:
            _STATS["hits"] += 1
            _LAST_CONF = hit[1]
            return hit[0]
        # Templates kwarg only when supplied: _decode replacements with
        # the older fixed signature (test fakes) must keep working.
        if templates is not None:
            raw = _decode(text, max_new, constrain, templates=templates)
        else:
            raw = _decode(text, max_new, constrain)
        _LAST_CONF = (math.exp(sum(_LOGPROBS) / len(_LOGPROBS))
                        if _LOGPROBS else None)
        if _CACHE_MAX > 0:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.clear()
            _CACHE[key] = (raw, _LAST_CONF)
        return raw


def decode_prompt(prompt_ids, max_new=200, constrain=None, templates=None):
    """Decode from a pre-built prompt (organ.render.build_prompt).

    Same contract as decode() (cache, lock, proposal tail parsing,
    confidence recording) over an explicit prompt: the schema-
    conditioned v2 path. The user-text ceiling does not apply (the
    prompt carries rendered specs); a hard 8192-byte prompt cap keeps
    prompt+answer inside any window this organ was built with."""
    global _LAST_CONF
    prompt_ids = list(prompt_ids)
    if not prompt_ids or len(prompt_ids) > 8192:
        return ""
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    key = (("prompt", tuple(prompt_ids)), bool(constrain), int(max_new),
           _ckpt_id(), _think_key(), id(templates) if templates else 0,
           _grammar_key())
    hit = _CACHE.get(key, _MISSING)
    if hit is not _MISSING:
        _STATS["hits"] += 1
        _LAST_CONF = hit[1]
        return hit[0]
    _STATS["misses"] += 1
    with _DECODE_LOCK:
        hit = _CACHE.get(key, _MISSING)
        if hit is not _MISSING:
            _STATS["hits"] += 1
            _LAST_CONF = hit[1]
            return hit[0]
        if templates is not None:
            raw = _decode("", max_new, constrain, prompt_ids=prompt_ids,
                          templates=templates)
        else:
            raw = _decode("", max_new, constrain, prompt_ids=prompt_ids)
        _LAST_CONF = (math.exp(sum(_LOGPROBS) / len(_LOGPROBS))
                      if _LOGPROBS else None)
        if _CACHE_MAX > 0:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.clear()
            _CACHE[key] = (raw, _LAST_CONF)
        return raw


def sample_decode(text, k=5, temp=0.7, max_new=320, constrain=None,
                  templates=None):
    """k sampled RAW decodes (trace + tail) at temperature, stepper path.

    The reasoning path's self-consistency pool: callers filter and vote.
    Stepper-only by design - a copy-gate (v7) or index checkpoint needs
    machinery the sampler does not carry, and returns [] rather than a
    silently different distribution. Honors the same 120-byte ceiling
    as decode(); holds _DECODE_LOCK like every other decode.
    """
    text = text.strip()
    if not accepts(text):
        return []
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN_SAMPLE", "0") == "1"
    temp = max(0.05, float(temp))
    with _DECODE_LOCK:
        m, torch, _pidx, base_state = _load()
        if base_state is not None or hasattr(m, "copy_gate"):
            return []
        from .kvcache import SlowStepper
        prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
        outs = []
        with torch.no_grad():
            for _ in range(max(1, int(k))):
                st = SlowStepper(m, window=int(getattr(m, "window", 128)))
                fsm = _fsm(constrain, templates) if constrain else None
                row = st.chunk(torch.tensor([prompt],
                                            dtype=torch.long))[0, -1].float()
                body = []
                for _step in range(max_new):
                    p = torch.softmax(row / float(temp), dim=-1)
                    p[256:] = 0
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
                    total = p.sum()
                    if float(total) <= 0:
                        break
                    p = p / total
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

_BY_DEVICE = {}


def _model_on(device):
    """The model this process decodes with on `device`, private per device.

    Not the model `_load()` hands out: that one is shared with the single-row
    path, whose loop builds cpu tensors, so moving it would turn a speedup into a
    device mismatch somewhere else at a later call.
    """
    if device in ("", "cpu", None):
        m, torch, pidx, base_state = _load()
        return m, torch, base_state
    _key = (device, _ckpt_id())
    hit = _BY_DEVICE.get(_key)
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
    _BY_DEVICE[_key] = (copy_of, torch, base_state)
    return _BY_DEVICE[_key]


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
    """
    device = (device if device is not None
              else os.environ.get("REBAR_DECODER_DEVICE", "") or "cpu")
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "1") == "1"
    texts = [t.strip() for t in texts]
    out = [""] * len(texts)
    work = []
    for i, t in enumerate(texts):
        if not accepts(t):
            continue
        key = (t, bool(constrain), int(max_new), _ckpt_id(), _think_key(),
               id(templates) if templates else 0, _grammar_key())
        hit = _CACHE.get(key, _MISSING)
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
                if _CACHE_MAX > 0:
                    if len(_CACHE) >= _CACHE_MAX:
                        _CACHE.clear()
                    _CACHE[key] = (proposal, None)  # batched: no score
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
    with torch.no_grad():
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
    return [_finalize(outs[i], fsm[i]) for i in range(rows_n)]


def _decode(text, max_new, constrain, prompt_ids=None, templates=None):
    """One pass through the model. decode() holds the contract and the cache."""
    _LOGPROBS.clear()
    fsm = _fsm(constrain, templates)
    prompt = (list(prompt_ids) if prompt_ids is not None
              else [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX))
    if backend() == "rust" and len(prompt) <= 2048:
        st = _rust()
        if st is not None:
            try:
                nxt = _pick_np(st.chunk(prompt), fsm)
                out = []
                for _ in range(max_new):
                    if nxt == EOT or nxt == 10 or nxt >= 256:
                        break
                    out.append(nxt)
                    if fsm is not None and not fsm.step(nxt):
                        break
                    nxt = _pick_np(st.byte(nxt), fsm)
                return _finalize(out, fsm)
            except Exception as e:
                sys.stderr.write(
                    "rebar decoder: the rust path failed, falling back (%s)\n"
                    % e)
    m, torch, pidx, base_state = _load()
    if base_state is not None:
        pidx.table.copy_(base_state[0])
        pidx.seen.copy_(base_state[1])
        if len(base_state) > 2:
            pidx.fp.copy_(base_state[2])
            pidx.pos.copy_(base_state[3])
            pidx.age.copy_(base_state[4])
    out = []
    with torch.no_grad():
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
            nxt = _pick(torch, _row(logits[0, -1]), fsm)
            for _ in range(max_new):
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                out.append(nxt)
                if fsm is not None and not fsm.step(nxt):
                    break
                if _mixer is not None:
                    _mixer.observe(nxt)
                logits = st.byte(torch.tensor([[nxt]], dtype=torch.long))
                nxt = _pick(torch, _row(logits[0, -1]), fsm)
        else:
            # index-model checkpoint: the index mutates per decode, and the
            # stepper does not carry it, so this path keeps the full forward.
            for _ in range(max_new):
                ids = torch.tensor([prompt + out], dtype=torch.long)
                logits, _ = m(ids, ids_cpu=ids, persistent_index=pidx)
                nxt = _pick(torch, logits[0, -1], fsm)
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                out.append(nxt)
                if fsm is not None and not fsm.step(nxt):
                    break
    return _finalize(out, fsm)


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
        if backend() != "rust" or _rust() is None:
            _load()
        decode("add milk to my shopping list")
    except Exception as e:
        sys.stderr.write("rebar decoder warm failed: %s\n" % e)
        return None
    return round((time.time() - t0) * 1000.0, 1)


def stats():
    """Cache and load counters, for /metrics and for the doctor."""
    return {"loaded": _M is not None or bool(_RS), "size": len(_CACHE),
            "max": _CACHE_MAX, "hits": _STATS["hits"],
            "misses": _STATS["misses"], "ckpt": _ckpt(),
            "backend": backend()}
