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
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
EOT = 256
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
_LOAD_LOCK = threading.Lock()
_DECODE_LOCK = threading.RLock()   # an index checkpoint mutates per decode


def _pointer_path():
    """Where a promotion records which checkpoint serves.

    Same resolution as distill.py, so one file decides and both readers agree.
    """
    env = os.environ.get("REBAR_DATA_ROOT", "").strip()
    if env:
        return os.path.join(env, "intent_ckpt.json")
    try:
        import rebartools.tool_ctl as tool_ctl
        return os.path.join(tool_ctl.DATA, "intent_ckpt.json")
    except Exception:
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
    if _RS is False:
        return "torch"
    try:
        import decoder_rs
    except Exception:
        return "torch"
    try:
        return "rust" if decoder_rs.fresh(_ckpt()) else "torch"
    except Exception:
        return "torch"


def _rust():
    """The loaded Rust stepper, or None. Loaded once, like the torch model."""
    global _RS
    if _RS is not None:
        return _RS or None
    try:
        import decoder_rs
        _RS = decoder_rs.load(_ckpt()) or False
    except Exception as e:
        sys.stderr.write("rebar decoder: no rust path (%s)\n" % e)
        _RS = False
    return _RS or None


def _pick_np(lg, fsm):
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


def _fsm(constrain):
    """The grammar a constrained decode steps, or None for a free decode."""
    if not constrain:
        return None
    from grammar import Grammar, battery_templates
    tp = os.environ.get("REBAR_GRAMMAR_TEMPLATES", "")
    loaded = None
    if tp and os.path.exists(tp):
        try:
            with open(tp) as fh:
                loaded = json.load(fh)
        except ValueError:
            loaded = None
    if isinstance(loaded, dict) and "bench" in loaded:
        from grammar import BenchGrammar
        return BenchGrammar(loaded["bench"])
    return Grammar(loaded if loaded else battery_templates())


def _proposal(out):
    """The bytes the model emitted, reduced to the canonical tail."""
    raw = bytes(out).decode("utf-8", "replace").strip()
    if " >> " in raw:
        raw = raw.rsplit(" >> ", 1)[1].strip()
    return raw


def _load():
    """Load the weights once, under a lock.

    The warm-up thread and the first abstain turn can arrive together at boot;
    without this, both build a model and one is thrown away after paying for
    it.
    """
    if _M is not None:
        return _M
    with _LOAD_LOCK:
        if _M is not None:
            return _M
        return _load_now()


def _load_now():
    global _M
    import torch  # lazy: heavy, CPU-only by design
    sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
    sys.path.insert(0, PARENT)
    from v6 import Rebar6, PersistentIndex
    ckpt = _ckpt()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    use_ix = "index_state" in ck
    # The window is built in, not tuned later: it sizes the carried keys and
    # the mask. An arm records what it was trained with in arm_kw; the user's
    # setting may ask for more, which is extrapolation and is logged as such.
    try:
        import rebartools.rebar_window as rebar_window
    except Exception:                      # imported from a different cwd
        rebar_window = None
    arm_kw = ck.get("arm_kw") if isinstance(ck.get("arm_kw"), dict) else {}
    trained = int(arm_kw.get("window", 128))
    window = (rebar_window.configured(default=trained)
              if rebar_window is not None else trained)
    kw = dict(levels=4, gdn2=True, use_index=use_ix, exact_every=4,
              moe=True, zp=True, window=window)
    m = Rebar6(d=128, layers=8, **kw)
    m.load_state_dict(ck["model"], strict=False)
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
        pidx.table = ck["index_state"]["table"].clone()
        pidx.seen = ck["index_state"]["seen"].clone()
        base_state = (ck["index_state"]["table"].clone(),
                      ck["index_state"]["seen"].clone())
    _M = (m, torch, pidx, base_state)
    return _M


def _pick(torch, lg, fsm):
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


def decode(text, max_new=200, constrain=None):
    """text -> canonical command ('' when the model proposes nothing).

    Trace-trained checkpoints emit the model's derivation steps before
    the canonical ('tool shopping | item milk >> add milk to my shopping
    list'); the proposal is the tail after the last ' >> ' marker. A
    plain-target checkpoint emits no marker, so the whole line is the
    proposal - both formats work with this one parser.

    constrain (or env REBAR_CONSTRAIN=1) decodes under the canonical
    grammar (grammar.py): every byte is masked to template-legal
    continuations. Plain-target checkpoints only - a trace-trained model
    would be blocked from emitting its trace prefix."""
    text = text.strip()
    if not accepts(text):
        return ""
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "0") == "1"
    key = (text, bool(constrain), int(max_new), _ckpt_id())
    hit = _CACHE.get(key, _MISSING)
    if hit is not _MISSING:
        _STATS["hits"] += 1
        return hit
    _STATS["misses"] += 1
    with _DECODE_LOCK:
        hit = _CACHE.get(key, _MISSING)   # a caller that waited may have won
        if hit is not _MISSING:
            _STATS["hits"] += 1
            return hit
        raw = _decode(text, max_new, constrain)
        if _CACHE_MAX > 0:
            if len(_CACHE) >= _CACHE_MAX:
                _CACHE.clear()
            _CACHE[key] = raw
        return raw


def _decode(text, max_new, constrain):
    """One pass through the model. decode() holds the contract and the cache."""
    fsm = _fsm(constrain)
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    if backend() == "rust":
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
                return _proposal(out)
            except Exception as e:
                sys.stderr.write(
                    "rebar decoder: the rust path failed, falling back (%s)\n"
                    % e)
    m, torch, pidx, base_state = _load()
    if base_state is not None:
        pidx.table.copy_(base_state[0])
        pidx.seen.copy_(base_state[1])
    out = []
    with torch.no_grad():
        if base_state is None:
            # weights-only doctrine: constant-cost windowed decode. The
            # SlowStepper replays the tile parts (z/bank/slow) per 64-byte
            # boundary and carries the 193-key window, so each byte costs one
            # block pass instead of a full re-forward (kvcache.py; equality
            # checked bit-exact against forward() before this shipped).
            from kvcache import SlowStepper
            st = SlowStepper(m)
            logits = st.chunk(torch.tensor([prompt], dtype=torch.long))
            nxt = _pick(torch, logits[0, -1], fsm)
            for _ in range(max_new):
                if nxt == EOT or nxt == 10 or nxt >= 256:
                    break
                out.append(nxt)
                if fsm is not None and not fsm.step(nxt):
                    break
                logits = st.byte(torch.tensor([[nxt]], dtype=torch.long))
                nxt = _pick(torch, logits[0, -1], fsm)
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
