"""REBAR pair scorer - inference side.

Loads the pair-tuned byte model (train_pair.py output) and answers one
question: is this user record RELATED to this document span? It is the
stage-2 of the knowledge join: purely lexical stage 1 already attaches
records that share a content stem with the question; this scorer adds the
same-subject pairs whose surface vocabulary is disjoint, and it must
refuse shared-word traps (zero wrong joins is its battery gate,
pair_battery.json).

Weights-only doctrine: no persistent index at train or inference time.
Enabled by env REBAR_PAIRS=1; checkpoint REBAR_PAIRS_CKPT (default
/data/ornith-byte/rebar8_pairs.pt).
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
from constants import EOT  # noqa: F401  (single definition in model/constants.py)
MAX_SPAN = 400  # longer spans are not the scorer's business

_M = None


def _load():
    global _M
    if _M is not None:
        return _M
    import torch  # lazy: heavy
    _ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "eclipse", "src")
    if os.path.isdir(_ecl):
        sys.path.insert(0, _ecl)
    sys.path.insert(0, PARENT)
    from v6 import Rebar6
    ckpt = os.environ.get("REBAR_PAIRS_CKPT",
                          "/data/ornith-byte/rebar8_pairs.pt")
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    kw = dict(ck.get("arm_kw") or
              dict(levels=4, gdn2=True, use_index=False, exact_every=4,
                   moe=True, zp=True))
    m = Rebar6(d=128, layers=8, **kw)
    m.load_state_dict(ck["model"], strict=False)
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    _M = (m, torch)
    return _M


def related(doc_span, title, value, max_new=4):
    """(doc span, record) -> True when the model says related.

    Fail-safe: any error, a missing checkpoint, or a malformed answer
    counts as NOT related - the join then keeps its lexical-stage
    behavior and never attaches on the scorer's word alone."""
    span = str(doc_span or "").strip()
    if not span or len(span) > MAX_SPAN:
        return False
    try:
        m, torch = _load()
    except Exception as e:  # pragma: no cover - env-dependent
        sys.stderr.write("rebar pair scorer unavailable: %s\n" % e)
        return False
    prompt = ("doc: %s\nrec: %s = %s\nrelated: "
              % (span, str(title), str(value)))
    ids = [EOT] + list(bytes(prompt, "utf-8"))
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            t = torch.tensor([ids + out], dtype=torch.long)
            logits, _ = m(t, ids_cpu=t)
            nxt = int(logits[0, -1].argmax())
            if nxt >= 256 or nxt == 10:
                break
            out.append(nxt)
    return bytes(out).decode("utf-8", "replace").strip() == "yes"


def available():
    return os.path.exists(os.environ.get(
        "REBAR_PAIRS_CKPT", "/data/ornith-byte/rebar8_pairs.pt"))
