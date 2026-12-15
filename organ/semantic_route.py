"""Learned semantic router: decoder hidden state + linear head -> tool:action.

Runtime half of the semantic-routing pilot (hardened v2). The artifact is a
small numpy bundle (``organ/semantic_head.npz`` by default):

    W        (C, D)  float32   linear head weights
    b        (C,)     float32   head bias
    mu       (D,)     float32   feature mean
    sd       (D,)     float32   feature scale
    classes  (C,)     strings   e.g. "shopping:create", negative "none:none"
    meta     JSON string        feature/prompt/decision policy/checkpoint
                                binding/class binding/normalization

The feature is taken by a forward hook on ``model.norm`` while the byte
decoder reads

    [EOT=256] + utf-8(normalize_text(text)) + b"\\ntool> "

and is chosen by ``meta["feature_spec"]``: the current artifact (meta v3) uses
``concat(l2(h[-1]), l2(h.mean(0)))`` (256-d), the L2-normalised final-position
pre-norm last-layer residual concatenated with the L2-normalised full-prompt
mean of the same layer. Legacy 128-d last-position heads are still accepted
when their feature_spec says so; an unknown or mismatched spec fails closed.

``route_many(texts, tools=None, batch_size=8)`` embeds uncached requests in
batched padded forwards and returns one result per input, identical to calling
``route(t, tools=tools)`` for each element (verified by the test suite).

Hardening contract (see research/jepa/pilot/REVIEW_adversarial.md):

- Decision policy is read from ``meta["decision_policy"]`` (``tau`` and
  ``margin_tau``); a missing/invalid policy fails closed (available() False,
  route() None). Abstain if argmax is ``none:none``, prob_top1 < tau, or
  prob_top1 - prob_top2 < margin_tau.
- The artifact is bound to the checkpoint it was trained on
  (``meta["ckpt_binding"]`` sha256 + byte size); a different checkpoint fails
  closed before the model is used.
- ``classes`` must match ``meta["classes"]`` / digest and the saved tool list;
  ``route(text, tools=...)`` refuses a predicted tool that is not in the live
  registry it is given.
- Text is normalized (control chars removed, whitespace collapsed, lowercased,
  edge filler words and trailing punctuation stripped) identically to training,
  and a normalized request longer than the decoder's 128-byte window
  (1 EOT + text + 7-byte suffix -> 120 text bytes) abstains instead of being
  silently truncated into a different command. Leading-polarity requests
  ("never ...", "do not ...", "don't ...") abstain deterministically; train and
  val positives contain no such leading form.
- Nothing here is imported eagerly beyond the standard library: torch and numpy
  are imported on the first ``route()`` / ``available()`` / ``meta()`` call.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
from collections import OrderedDict

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HEAD = os.path.join(_REPO, "organ", "semantic_head.npz")
DEFAULT_CKPT = os.path.join(_REPO, "models", "rebar-intent-v3d.pt")

EOT = 256
TOOL_PREFIX = list(b"\ntool> ")
SUFFIX_BYTES = len(bytes(TOOL_PREFIX))
WINDOW_BYTES = 128
# 1 EOT + text + 7-byte suffix must fit the decoder's carried window.
MAX_TEXT_BYTES = WINDOW_BYTES - 1 - SUFFIX_BYTES  # 120
# Shortest legitimate request in the training split is 11 bytes after
# normalization; 3-4 byte fragments like "sql" or "json" are out of the
# learned text distribution and route on noise, so they abstain.
MIN_TEXT_BYTES = 6
# Out-of-distribution text gate, calibrated below the training distribution:
# val positives (normalized) have >= 13 alphabetic chars, >= 10 distinct
# letters, >= 0.857 alphanumeric share and a busiest character at <= 0.304
# of the compact text. The bounds leave margin under those minima and reject
# junk such as one repeated letter, emoji-only strings, or bare digits, which
# otherwise land on a confident class.
MIN_ALPHA_CHARS = 8
MIN_DISTINCT_LETTERS = 4
MAX_SINGLE_CHAR_SHARE = 0.5
MIN_ALNUM_SHARE = 0.75
CACHE_SIZE = 512

NORMALIZATION_VERSION = "v2"

_HEAD_ENV = "REBAR_SEMANTIC_HEAD"
_CKPT_ENV = "REBAR_SEMANTIC_CKPT"

_FILLERS = (
    "when you get a chance",
    "thank you",
    "thanks",
    "please",
    "you know",
    "pls",
    "hey",
    "um",
    "uh",
    "so",
    "like",
)
_EDGE_PUNCT = " \t.,!?;:"
_POLARITY_RE = re.compile(
    r"^(never|do not|don't|does not|did not|cannot|can't|won't|should not)\b"
)

_LOCK = threading.Lock()
_STATE = None
_CACHE: "OrderedDict[str, dict | None]" = OrderedDict()


def normalize_text(text):
    """Canonical request string, or None when nothing routable remains.

    Applied identically at training feature extraction and at runtime:
    control characters become spaces, whitespace is collapsed, the text is
    lowercased, trailing punctuation and leading/trailing filler words are
    stripped. Non-str input returns None.
    """
    if not isinstance(text, str):
        return None
    chars = []
    for ch in text:
        if ch.isprintable() or ch.isspace():
            chars.append(ch)
        else:
            chars.append(" ")
    s = " ".join("".join(chars).split()).lower()
    for _ in range(4):
        before = s
        s = s.strip(_EDGE_PUNCT)
        for f in _FILLERS:
            if s == f:
                s = ""
                break
            if s.startswith(f + " "):
                s = s[len(f) + 1:].lstrip()
            if s.endswith(" " + f):
                s = s[: -len(f) - 1].rstrip()
        if s == before:
            break
    if not s:
        return None
    return s


def _negated(norm):
    return bool(_POLARITY_RE.match(norm))


def _text_too_long(norm):
    return len(norm.encode("utf-8", errors="replace")) > MAX_TEXT_BYTES


def _text_too_short(norm):
    return len(norm.encode("utf-8", errors="replace")) < MIN_TEXT_BYTES


def _text_low_quality(norm):
    """True for OOD junk the head was never trained to abstain from.

    Requires enough letters, enough distinct letters, a minimum share of
    alphanumeric characters, and no single character dominating the text.
    """
    letters = [c for c in norm if c.isalpha()]
    if len(letters) < MIN_ALPHA_CHARS:
        return True
    if len(set(letters)) < MIN_DISTINCT_LETTERS:
        return True
    compact = norm.replace(" ", "")
    if not compact:
        return True
    counts = {}
    for c in compact:
        counts[c] = counts.get(c, 0) + 1
    if max(counts.values()) / len(compact) > MAX_SINGLE_CHAR_SHARE:
        return True
    alnum = sum(1 for c in compact if c.isalnum())
    if alnum / len(compact) < MIN_ALNUM_SHARE:
        return True
    return False


def _head_sig(path):
    """Cheap identity of the artifact file for cross-process swap detection."""
    try:
        st = os.stat(path)
        return (path, st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def _head_path():
    return os.environ.get(_HEAD_ENV) or DEFAULT_HEAD


def _ckpt_path():
    return os.environ.get(_CKPT_ENV) or DEFAULT_CKPT


def _drop_state():
    global _STATE
    st = _STATE
    _STATE = None
    if st is not None:
        handle = st.get("handle")
        if handle is not None:
            try:
                handle.remove()
            except Exception:
                pass
    _CACHE.clear()


def reset_cache():
    """Forget the loaded model, the head and every cached route."""
    with _LOCK:
        _drop_state()


def _as_text(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8")
    if hasattr(value, "item") and not isinstance(value, str):
        try:
            value = value.item()
        except Exception:
            return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8")
    if isinstance(value, str):
        return value
    return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(value):
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_policy(meta):
    """Extract (tau, margin_tau) from meta or raise; never default to 0."""
    dp = meta.get("decision_policy")
    tau = margin = None
    if isinstance(dp, dict):
        tau = _num(dp.get("tau"))
        margin = _num(dp.get("margin_tau"))
    if tau is None:
        tau = _num(meta.get("threshold"))
    if margin is None:
        margin = _num(meta.get("margin"))
    if tau is None or margin is None:
        raise ValueError("artifact lacks a usable decision_policy tau/margin_tau")
    if not (0.0 < tau <= 1.0) or not (0.0 <= margin <= 1.0):
        raise ValueError("decision policy values outside range")
    return tau, margin


def _parse_feature_spec(meta, dim):
    """Return (feature_kind, l2_eps) and validate it against the head width.

    Supported kinds:
      "last"          128-d  pre-norm last-layer residual at h[-1]
      "l2_last_mean"  256-d  concat(l2(h[-1]), l2(h.mean(0)))
    Legacy artifacts with a 128-d head and no feature_spec default to "last".
    Anything else (unknown pool, dimension mismatch) raises, failing closed.
    """
    spec = meta.get("feature_spec")
    eps = 1e-9
    kind = None
    if isinstance(spec, dict):
        pool = str(spec.get("pool") or "")
        sd = spec.get("dim")
        if "l2_eps" in spec and _num(spec.get("l2_eps")) is not None:
            eps = float(spec["l2_eps"])
        if "concat" in pool and "mean" in pool:
            kind = "l2_last_mean"
        elif "last" in pool and "mean" not in pool:
            kind = "last"
        elif not pool:
            kind = "l2_last_mean" if dim == 256 else "last" if dim == 128 else None
        else:
            kind = None
        if kind is not None and sd is not None:
            try:
                sd_i = int(sd)
            except (TypeError, ValueError):
                raise ValueError("feature_spec dim is not an integer")
            want = 256 if kind == "l2_last_mean" else 128
            if sd_i != want:
                raise ValueError("feature_spec dim disagrees with its pool")
    else:
        kind = "l2_last_mean" if dim == 256 else "last" if dim == 128 else None
    if kind is None:
        raise ValueError("unsupported feature_spec")
    want = 256 if kind == "l2_last_mean" else 128
    if dim != want:
        raise ValueError("head width disagrees with the feature spec")
    return kind, eps


def _load_head(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        for req in ("W", "b", "mu", "sd", "classes", "meta"):
            if req not in keys:
                raise ValueError("artifact missing " + req)
        W = np.asarray(z["W"], dtype=np.float32)
        b = np.asarray(z["b"], dtype=np.float32).reshape(-1)
        mu = np.asarray(z["mu"], dtype=np.float32).reshape(-1)
        sd = np.asarray(z["sd"], dtype=np.float32).reshape(-1)
        raw_classes = np.asarray(z["classes"]).reshape(-1)
        raw_meta = z["meta"]
        if getattr(raw_meta, "shape", None) == ():
            raw_meta = raw_meta.item()
        text = _as_text(raw_meta)
        if not text:
            raise ValueError("artifact meta missing")
        meta = json.loads(text)
        if not isinstance(meta, dict):
            raise ValueError("artifact meta is not a JSON object")
    classes = []
    for item in raw_classes.tolist():
        name = _as_text(item)
        if name is None:
            raise ValueError("class label is not a string")
        classes.append(name)
    if W.ndim != 2 or not classes:
        raise ValueError("bad head shape")
    C, D = W.shape
    if b.shape != (C,) or mu.shape != (D,) or sd.shape != (D,) or len(classes) != C:
        raise ValueError("head shapes disagree")
    if not (np.isfinite(W).all() and np.isfinite(b).all()
            and np.isfinite(mu).all() and np.isfinite(sd).all()):
        raise ValueError("head carries non-finite values")
    if len(set(classes)) != len(classes):
        raise ValueError("duplicate class labels")
    if "none:none" not in classes:
        raise ValueError("artifact has no none:none class")
    tools = set()
    for c in classes:
        if c == "none:none":
            continue
        parts = c.split(":")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError("class label is not tool:action: " + c)
        tools.add(parts[0])
    meta_classes = meta.get("classes")
    if not isinstance(meta_classes, list) or list(meta_classes) != classes:
        raise ValueError("artifact classes disagree with meta classes")
    meta_tools = meta.get("tools")
    if not isinstance(meta_tools, list) or sorted(meta_tools) != sorted(tools):
        raise ValueError("artifact tools disagree with meta tools")
    digest_expected = meta.get("class_digest")
    if digest_expected is not None:
        digest_actual = hashlib.sha256("\n".join(classes).encode("utf-8")).hexdigest()
        if digest_expected != digest_actual:
            raise ValueError("artifact class digest mismatch")
    tau, margin = _parse_policy(meta)
    binding = meta.get("ckpt_binding")
    if not isinstance(binding, dict) or not binding.get("sha256"):
        raise ValueError("artifact is not bound to a checkpoint")
    kind, l2_eps = _parse_feature_spec(meta, D)
    # A zero scale would make one coordinate infinite; leave such a coordinate
    # centred instead of turning a corrupt artifact into NaN confidences.
    sd = np.where(np.abs(sd) < 1e-12, np.float32(1.0), sd).astype(np.float32)
    return {
        "W": W, "b": b, "mu": mu, "sd": sd, "classes": classes, "meta": meta,
        "threshold": tau, "margin": margin, "tools": sorted(tools),
        "ckpt_binding": binding, "kind": kind, "l2_eps": l2_eps,
    }


def _verify_ckpt_binding(binding, ckpt_path):
    expected_sha = str(binding.get("sha256") or "")
    expected_size = binding.get("size")
    if not expected_sha:
        raise ValueError("artifact has no checkpoint binding")
    if expected_size is not None and os.path.getsize(ckpt_path) != int(expected_size):
        raise ValueError("checkpoint size differs from the artifact binding")
    if sha256_file(ckpt_path) != expected_sha:
        raise ValueError("checkpoint hash differs from the artifact binding")


def _load_model(ckpt_path):
    import torch  # noqa: F401  (load_arm expects torch to be importable)
    from loader import load_arm

    model_dir = os.path.join(_REPO, "model")
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    model, _ck = load_arm(ckpt_path, device="cpu")
    model.eval()
    return model


def _refresh_head_locked(state):
    """Reload only the head when the artifact file changed since it was loaded.

    Another process may atomically replace the artifact (the auto-retrain
    path does exactly that). Steady state is one stat() per call; when the
    path or the file identity changed, the head is reloaded against the
    existing model, the route cache is cleared, and a corrupt or
    differently-bound artifact fails closed. The checkpoint is not reloaded.
    """
    global _STATE
    head_path = _head_path()
    sig = _head_sig(head_path)
    if head_path == state.get("head_path") and sig == state.get("head_sig"):
        return state
    try:
        head = _load_head(head_path)
        _verify_ckpt_binding(head["ckpt_binding"], _ckpt_path())
        refreshed = dict(head)
        refreshed.update({
            "model": state["model"],
            "handle": state["handle"],
            "captured": state["captured"],
            "head_path": head_path,
            "head_sig": sig,
        })
        _STATE = refreshed
        _CACHE.clear()
        return refreshed
    except Exception:
        _drop_state()
        return None


def _ensure_locked():
    global _STATE
    if _STATE is not None:
        return _refresh_head_locked(_STATE)
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        ckpt_path = _ckpt_path()
        head_path = _head_path()
        head = _load_head(head_path)
        _verify_ckpt_binding(head["ckpt_binding"], ckpt_path)
        model = _load_model(ckpt_path)
        captured = []

        def _hook(_mod, inp, _out):
            captured.append(inp[0].detach())

        handle = model.norm.register_forward_hook(_hook)
        state = dict(head)
        state.update({"model": model, "handle": handle, "captured": captured,
                      "head_path": head_path,
                      "head_sig": _head_sig(head_path)})
        _STATE = state
        return state
    except Exception:
        # Missing file, corrupt artifact, failed checkpoint decode, binding or
        # policy mismatch: all mean "not available", never a raise into the
        # serving path.
        _drop_state()
        return None


def available():
    """True when the artifact and checkpoint exist, load, and bind together."""
    with _LOCK:
        return _ensure_locked() is not None


def meta():
    """Artifact metadata (parsed JSON `meta` key); {} when unavailable."""
    try:
        with _LOCK:
            state = _ensure_locked()
            return dict(state["meta"]) if state is not None else {}
    except Exception:
        return {}


def policy():
    """Effective decision thresholds {"tau": float, "margin_tau": float}."""
    try:
        with _LOCK:
            state = _ensure_locked()
            if state is None:
                return {}
            return {"tau": float(state["threshold"]), "margin_tau": float(state["margin"])}
    except Exception:
        return {}


def _encode(norm):
    return norm.encode("utf-8", errors="replace")


def _row_feature(state, h):
    """One row's feature from its hidden sequence h: (T, 128) float32 array."""
    import numpy as np

    kind = state.get("kind", "last")
    if kind == "l2_last_mean":
        eps = float(state.get("l2_eps", 1e-9))
        last = h[-1]
        mean = h.mean(axis=0)
        nl = float(np.linalg.norm(last))
        nm = float(np.linalg.norm(mean))
        return np.concatenate([last / max(nl, eps), mean / max(nm, eps)])
    return h[-1]


def _decide(state, x):
    """Feature row -> route dict | None (threshold/margin/none policy)."""
    import numpy as np

    x = (x - state["mu"]) / state["sd"]
    logits = state["W"] @ x + state["b"]
    z = logits - float(np.max(logits))
    exps = np.exp(z)
    probs = exps / float(np.sum(exps))
    order = np.argsort(-probs)
    top = int(order[0])
    label = state["classes"][top]
    p1 = float(probs[top])
    p2 = float(probs[int(order[1])]) if len(order) > 1 else 0.0
    margin = p1 - p2
    if not (math.isfinite(p1) and math.isfinite(margin)):
        return None
    if label == "none:none":
        return None
    parts = label.split(":")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    if p1 < state["threshold"] or margin < state["margin"]:
        return None
    return {"tool": parts[0], "action": parts[1], "confidence": p1, "margin": margin}


def _infer_batch(state, norms):
    """Route a list of normalized texts in one padded forward; result per text.

    Right padding is causal-safe: the hidden state at each row's last real
    position is computed only from that row's own prefix, so it equals the
    per-text forward. Rows are read at their own length, including the mean
    pool over real positions only.
    """
    import torch

    if not norms:
        return []
    rows = [[EOT] + list(_encode(norm)) + TOOL_PREFIX for norm in norms]
    lens = [len(r) for r in rows]
    width = max(lens)
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    for b, row in enumerate(rows):
        ids[b, :len(row)] = torch.tensor(row, dtype=torch.long)
    captured = state["captured"]
    captured.clear()
    with torch.no_grad():
        state["model"](ids)
    if not captured:
        return [None] * len(rows)
    hidden = captured[-1]
    if hidden.dim() != 3 or hidden.shape[0] != len(rows):
        return [None] * len(rows)
    out = []
    for b in range(len(rows)):
        h = hidden[b, :lens[b]].detach().to(torch.float32).cpu().numpy()
        try:
            x = _row_feature(state, h)
            out.append(_decide(state, x))
        except Exception:
            out.append(None)
    return out


def _infer(state, norm):
    return _infer_batch(state, [norm])[0]


def route(text, tools=None):
    """Route a request to {"tool", "action", "confidence", "margin"} or None.

    Abstains (None) when the artifact or checkpoint is missing/corrupt or not
    bound together, the request is empty/whitespace, longer than the decoder's
    window budget after normalization (or shorter than MIN_TEXT_BYTES),
    starts with a leading negation, the prediction is the none class, the
    label is malformed, confidence/margin fall below the artifact thresholds,
    or the predicted tool is not in the optional live registry ``tools``
    (mapping or iterable of tool names).
    Malformed inputs and load failures never raise.
    """
    norm = normalize_text(text)
    if norm is None or _text_too_short(norm) or _text_too_long(norm) \
            or _negated(norm) or _text_low_quality(norm):
        return None
    allowed = None
    if tools is not None:
        try:
            allowed = set(tools.keys()) if hasattr(tools, "keys") else set(tools)
        except Exception:
            return None
        allowed = {_as_text(t) for t in allowed}
    with _LOCK:
        state = _ensure_locked()
        if state is None:
            return None
        if norm in _CACHE:
            _CACHE.move_to_end(norm)
            res = _CACHE[norm]
        else:
            try:
                res = _infer(state, norm)
            except Exception:
                return None
            _CACHE[norm] = res
            if len(_CACHE) > CACHE_SIZE:
                _CACHE.popitem(last=False)
        if res is None:
            return None
        if allowed is not None and res["tool"] not in allowed:
            return None
        return dict(res)


def warm():
    """Load the head and checkpoint now; True when the router is available."""
    with _LOCK:
        return _ensure_locked() is not None


def route_many(texts, tools=None, batch_size=8):
    """Batch form of route(): one result per input, same semantics.

    Uncached requests are embedded in padded batches of `batch_size` (4-8 is
    the measured sweet spot on CPU; larger regresses on a loaded host). Every
    input is normalized/screened individually, cached by normalized text like
    route(), and filtered by `tools` the same way. Failures never raise; bad
    inputs and unavailable artifacts yield None in their slots.
    """
    try:
        items = list(texts)
    except Exception:
        return []
    n = len(items)
    results = [None] * n
    if n == 0:
        return results
    try:
        allowed = None
        if tools is not None:
            try:
                allowed = set(tools.keys()) if hasattr(tools, "keys") else set(tools)
            except Exception:
                return results
            allowed = {_as_text(t) for t in allowed}
        norms = []
        for t in items:
            norm = normalize_text(t)
            if norm is None or _text_too_short(norm) or _text_too_long(norm) \
                    or _negated(norm) or _text_low_quality(norm):
                norms.append(None)
            else:
                norms.append(norm)
        try:
            bs = int(batch_size)
        except Exception:
            bs = 8
        if bs < 1:
            bs = 1
        with _LOCK:
            state = _ensure_locked()
            if state is None:
                return results
            pending = []
            seen = set()
            # Keep results locally for the whole call: the bounded LRU cache
            # evicts entries when more than CACHE_SIZE distinct inputs are
            # batched, so reading back from _CACHE alone would turn early
            # results into None.
            resolved = {}
            for norm in norms:
                if norm is None:
                    continue
                if norm in _CACHE:
                    _CACHE.move_to_end(norm)
                    resolved[norm] = _CACHE[norm]
                elif norm not in seen:
                    seen.add(norm)
                    pending.append(norm)
            for start in range(0, len(pending), bs):
                chunk = pending[start:start + bs]
                try:
                    outs = _infer_batch(state, chunk)
                except Exception:
                    outs = [None] * len(chunk)
                for norm, res in zip(chunk, outs):
                    resolved[norm] = res
                    _CACHE[norm] = res
                    if len(_CACHE) > CACHE_SIZE:
                        _CACHE.popitem(last=False)
            out = []
            for norm in norms:
                if norm is None:
                    out.append(None)
                    continue
                res = resolved.get(norm)
                if res is None:
                    out.append(None)
                    continue
                if allowed is not None and res["tool"] not in allowed:
                    out.append(None)
                else:
                    out.append(dict(res))
            return out
    except Exception:
        return results
