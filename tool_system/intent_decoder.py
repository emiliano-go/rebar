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
"""
# rebar layout: the network lives in model/
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
EOT = 256
TOOL_PREFIX = b"\ntool> "
MAX_TEXT = 120  # longer requests are not the decoder's business

_M = None


def _load():
    global _M
    if _M is not None:
        return _M
    import torch  # lazy: heavy, CPU-only by design
    sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
    sys.path.insert(0, PARENT)
    from v6 import Rebar6, PersistentIndex
    ckpt = os.environ.get("REBAR_INTENT_CKPT",
                          "/data/ornith-byte/rebar8_intent.pt")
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
    if not text or len(text) > MAX_TEXT:
        return ""
    m, torch, pidx, base_state = _load()
    if constrain is None:
        constrain = os.environ.get("REBAR_CONSTRAIN", "0") == "1"
    fsm = None
    if constrain:
        from grammar import Grammar, battery_templates
        tp = os.environ.get("REBAR_GRAMMAR_TEMPLATES", "")
        loaded = None
        if tp and os.path.exists(tp):
            import json
            with open(tp) as fh:
                loaded = json.load(fh)
        if isinstance(loaded, dict) and "bench" in loaded:
            from grammar import BenchGrammar
            fsm = BenchGrammar(loaded["bench"])
        else:
            fsm = Grammar(loaded if loaded else battery_templates())
    if base_state is not None:
        pidx.table.copy_(base_state[0])
        pidx.seen.copy_(base_state[1])
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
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
    raw = bytes(out).decode("utf-8", "replace").strip()
    if " >> " in raw:
        raw = raw.rsplit(" >> ", 1)[1].strip()
    return raw


def available():
    return os.path.exists(os.environ.get(
        "REBAR_INTENT_CKPT", "/data/ornith-byte/rebar8_intent.pt"))
