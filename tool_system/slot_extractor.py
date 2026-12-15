"""REBAR slot extractor - inference side (args wall build).

Loads the byte-level BIO tagger (train_slot.py output) on CPU and maps
text -> copy-only value spans [(start, end, kind, value), ...] with kind
"num" or "str". The tagger only SELECTS bytes, never generates them, so
a span is by construction an exact substring of the request - it can
never inject a value the user did not type. tool_ctl._slot_fill uses it
for call-style specs only (REBAR_SLOT=1, checkpoint REBAR_SLOT_CKPT,
default /data/ornith-byte/rebar8_slot_v1.pt); a load failure degrades to
the deterministic parser's fields untouched.
"""
# rebar layout: the network lives in model/
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "model"))
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
MAXLEN = 192
from constants import EOT  # noqa: E402,F401  (model/constants.py, path set above)

_M = None

_EDGE = " \t,:;'\".!?()[]{}<>-_"
_STOP = {"the", "a", "an", "to", "of", "for", "with", "and", "in", "on",
         "at", "is", "was", "are", "please", "my", "i", "it", "that",
         "this", "from", "by", "be", "as"}
_RE_NUM = re.compile(r"-?\d+(?:\.\d+)?\Z")


def _trim(val):
    """Drop leading/trailing stopword tokens ("the dark knight" ->
    "dark knight"); whole-stopword spans ("my") vanish. Trims words,
    not characters, so the result stays a contiguous substring."""
    words = val.split(" ")
    a, b = 0, len(words)
    while a < b and words[a].lower().strip(_EDGE) in _STOP:
        a += 1
    while b > a and words[b - 1].lower().strip(_EDGE) in _STOP:
        b -= 1
    if a >= b:
        return None
    core = " ".join(words[a:b])
    if core in val:
        return core
    return " ".join(w for w in words[a:b] if w.strip()) or None


def ckpt():
    return os.environ.get("REBAR_SLOT_CKPT",
                          "/data/ornith-byte/rebar8_slot_v1.pt")


def available():
    return os.environ.get("REBAR_SLOT") == "1" and os.path.exists(ckpt())


def _load():
    global _M
    if _M is not None:
        return _M
    import torch  # lazy: heavy, CPU-only by design
    import torch.nn as nn
    _ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "eclipse", "src")
    if os.path.isdir(_ecl):
        sys.path.insert(0, _ecl)
    sys.path.insert(0, PARENT)
    from v6 import Rebar6
    ck = torch.load(ckpt(), map_location="cpu", weights_only=True)
    m = Rebar6(d=128, layers=8, levels=4, gdn2=True, use_index=False,
              exact_every=4, moe=True, zp=True)
    m.load_state_dict(ck["model"], strict=False)
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    head = nn.Linear(128, 5)
    sd = {k[len("tag_head."):]: v for k, v in ck["model"].items()
          if k.startswith("tag_head.")}
    if sd:
        head.load_state_dict(sd)
    cap = {}

    def _hook(mod, inp, out):
        cap["h"] = out

    m.norm.register_forward_hook(_hook)
    _M = (m, torch, head, cap)
    return _M


def _spans(tags):
    out, i = [], 0
    while i < len(tags):
        if tags[i] in (1, 3):
            j = i + 1
            want = 2 if tags[i] == 1 else 4
            while j < len(tags) and tags[j] == want:
                j += 1
            out.append((i, j, "num" if tags[i] == 1 else "str"))
            i = j
        else:
            i += 1
    return out


def decode(text):
    """[(start, end, kind, value)] - byte offsets into text's UTF-8
    encoding; value is the exact substring."""
    m, torch, head, cap = _load()
    b = text.encode("utf-8")[:MAXLEN]
    if not b:
        return []
    ids = torch.tensor([list(b)])
    with torch.no_grad():
        m(ids)
        tl = head(cap["h"])[0].argmax(-1).tolist()
    out = []
    for s, e, kind in _spans(tl[:len(b)]):
        while s < e and chr(b[s]) in _EDGE:
            s += 1
        while e > s and chr(b[e - 1]) in _EDGE:
            e -= 1
        val = b[s:e].decode("utf-8", "replace").strip()
        if len(val) < 2 and not (kind == "num" and val.isdigit()):
            continue
        if kind == "num" and not _RE_NUM.match(val):
            continue
        if kind == "str":
            val = _trim(val)
            if not val:
                continue
        out.append((s, e, kind, val))
    return out
