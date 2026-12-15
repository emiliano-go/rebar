"""Zero-shot spec-embedding tool router: frozen decoder hidden features.

A tool is described by its registry spec (name, description, keywords,
nouns, phrasing templates, field names).  Each spec is encoded as a small
set of text chunks with the same frozen 3M byte decoder used by
``organ.semantic_route`` - prompt ``[EOT=256] + utf8(text) + b"\\ntool> "``,
feature ``concat(l2(h[-1]), l2(h.mean(0)))`` (256-d, pre-norm last-layer
residual captured by a forward hook on ``model.norm``) - and the chunk
vectors are averaged and L2-normalised.  A request is encoded the same way;
the router returns the tool whose spec cosine is highest, subject to
``tau1`` (top-1 cosine) and ``tau2`` (top1 - top2 margin).

No training is needed for a newly registered tool: add it to the registry,
its spec vector is built lazily and cached under ``spec_digest(tools)``.
Only tool routing is predicted (no action, no slot values); the keyword
doorman remains the first-priority router and this module never changes
any default path.

API:
  available() -> bool
  spec_digest(tools=None) -> hex str
  route(text, tools=None) -> {"tool", "confidence", "margin"} | None
  query_vector(text) -> list[float] | None   (L2-normalised 256-d)
  spec_vector(name, spec) -> list[float] | None
  warm() -> bool
  reset_cache()
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
from collections import OrderedDict

from organ.semantic_route import (
    EOT,
    TOOL_PREFIX,
    _as_text,
    _negated,
    _text_too_long,
    _text_too_short,
    normalize_text,
)

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT = os.path.join(_REPO, "models", "rebar-intent-v3d.pt")
DEFAULT_REGISTRY = os.path.join(_REPO, "tool_system", "rebartools", "tools_registry.json")

_CKPT_ENV = "REBAR_SPEC_ROUTE_CKPT"
_REGISTRY_ENV = "REBAR_SPEC_ROUTE_REGISTRY"

# Thresholds calibrated on research/jepa/data/train.jsonl only (600 positives
# + 200 negatives, 6 trained tools; whitened spec-chunk cosine, grid search
# subject to train false-route <= 0.05).  Never tuned on held-out sets.
# See research/jepa/pilot/REPORT_spec_route.md.
TAU1 = 0.25
TAU2 = 0.0

CHUNK_BYTES = 110
CACHE_SIZE = 512
_SPEC_CACHE_LIMIT = 8

_LOCK = threading.Lock()
_STATE = None
_SPEC_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_QUERY_CACHE: "OrderedDict[str, list]" = OrderedDict()
_ROUTE_CACHE: "OrderedDict[tuple, dict | None]" = OrderedDict()


# --------------------------------------------------------------- registry ---
def _default_tools():
    path = os.environ.get(_REGISTRY_ENV) or DEFAULT_REGISTRY
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict) and isinstance(raw.get("tools"), list):
        raw = raw["tools"]
    out = {}
    if isinstance(raw, list):
        for spec in raw:
            if isinstance(spec, dict) and spec.get("name"):
                out[str(spec["name"])] = spec
    elif isinstance(raw, dict):
        for name, spec in raw.items():
            if isinstance(spec, dict):
                out[str(name)] = spec
    return out


def _resolve_tools(tools):
    """Mapping name -> spec dict, or None when the input is unusable."""
    try:
        if tools is None:
            return _default_tools()
        if isinstance(tools, dict):
            out = {}
            for name, spec in tools.items():
                key = _as_text(name)
                if key is None:
                    return None
                if isinstance(spec, dict):
                    out[key] = spec
                elif isinstance(spec, str):
                    out[key] = {"name": key, "description": spec}
                else:
                    # Objects exposing .get (e.g. small spec wrappers).
                    try:
                        out[key] = dict(spec)  # type: ignore[arg-type]
                    except Exception:
                        return None
            return out
        # Iterable of tool names: look them up in the default registry.
        names = [_as_text(n) for n in tools]
        if any(n is None for n in names):
            return None
        base = _default_tools()
        return {n: base[n] for n in names if n in base}
    except Exception:
        return None


def _canonical_spec(name, spec):
    try:
        return json.dumps(spec, sort_keys=True, default=str, separators=(",", ":"))
    except Exception:
        return repr(spec)


def spec_digest(tools=None):
    """Stable hex digest of a registry (names + specs); '' when unusable."""
    resolved = _resolve_tools(tools)
    if resolved is None:
        return ""
    h = hashlib.sha256()
    for name in sorted(resolved):
        h.update(name.encode("utf-8", errors="replace"))
        h.update(b"\0")
        h.update(_canonical_spec(name, resolved[name]).encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


# -------------------------------------------------------------- spec text ---
def _spec_text(name, spec):
    pieces = [str(name).replace("_", " ")]
    if not isinstance(spec, dict):
        return " . ".join(pieces)
    desc = spec.get("description")
    if desc:
        pieces.append(str(desc))
    for key in ("keywords", "strong_keywords"):
        vals = spec.get(key)
        if isinstance(vals, (list, tuple)):
            pieces.append(" ".join(str(v) for v in vals))
    nouns = spec.get("nouns")
    if isinstance(nouns, dict):
        for vals in nouns.values():
            if isinstance(vals, (list, tuple)):
                pieces.append(" ".join(str(v) for v in vals))
            elif vals:
                pieces.append(str(vals))
    phr = spec.get("phrasing")
    if isinstance(phr, list):
        for item in phr:
            if isinstance(item, (list, tuple)) and item:
                pieces.append(str(item[0]).replace("{", " ").replace("}", " "))
                if len(item) > 1 and isinstance(item[1], dict):
                    for v in item[1].values():
                        pieces.append(str(v).replace("{", " ").replace("}", " "))
    fields = spec.get("fields")
    if isinstance(fields, dict):
        pieces.append(" ".join(str(k) for k in fields))
        pieces.append(" ".join(str(v) for v in fields.values()))
    return " . ".join(p for p in pieces if p)


def _chunks(text, limit=CHUNK_BYTES):
    """Split text into <= limit-byte chunks on spaces (UTF-8 safe)."""
    out = []
    cur = ""
    for word in text.split():
        cand = (cur + " " + word).strip() if cur else word
        if len(cand.encode("utf-8", errors="replace")) <= limit:
            cur = cand
            continue
        if cur:
            out.append(cur)
            cur = ""
        wb = word.encode("utf-8", errors="replace")
        if len(wb) <= limit:
            cur = word
        else:
            # Hard-split an unbreakable token on character boundaries.
            piece = ""
            for ch in word:
                if len((piece + ch).encode("utf-8", errors="replace")) > limit:
                    if piece:
                        out.append(piece)
                    piece = ch
                else:
                    piece += ch
            cur = piece
    if cur:
        out.append(cur)
    return out


# ------------------------------------------------------------------ model ---
def _ckpt_path():
    return (
        os.environ.get(_CKPT_ENV)
        or os.environ.get("REBAR_SEMANTIC_CKPT")
        or DEFAULT_CKPT
    )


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
    _SPEC_CACHE.clear()
    _QUERY_CACHE.clear()
    _ROUTE_CACHE.clear()


def reset_cache():
    """Forget the model, spec/query vectors and route results."""
    with _LOCK:
        _drop_state()


def _load_model(ckpt_path):
    import torch  # noqa: F401

    from loader import load_arm

    model_dir = os.path.join(_REPO, "model")
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    model, _ck = load_arm(ckpt_path, device="cpu")
    model.eval()
    return model


def _ensure_locked():
    global _STATE
    if _STATE is not None:
        return _STATE
    try:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        model = _load_model(_ckpt_path())
        captured = []

        def _hook(_mod, inp, _out):
            captured.append(inp[0].detach())

        handle = model.norm.register_forward_hook(_hook)
        _STATE = {"model": model, "handle": handle, "captured": captured}
        return _STATE
    except Exception:
        _drop_state()
        return None


def available():
    """True when the checkpoint loads and hidden features can be taken."""
    with _LOCK:
        return _ensure_locked() is not None


def warm():
    """Load the model now; True when available."""
    with _LOCK:
        return _ensure_locked() is not None


def _prompt(text):
    return [EOT] + list(text.encode("utf-8", errors="replace")) + TOOL_PREFIX


def _features_locked(state, norms):
    """256-d features for normalized texts, batched padded forward.

    Each row is read at its own length; right padding is causal-safe, so the
    last-position hidden and the mean pool over real positions match a
    per-text forward.
    """
    import numpy as np
    import torch

    if not norms:
        return []
    rows = [_prompt(n) for n in norms]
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
    eps = 1e-9
    out = []
    for b in range(len(rows)):
        h = hidden[b, :lens[b]].detach().to(torch.float32).cpu().numpy()
        last = h[-1]
        mean = h.mean(axis=0)
        nl = float(np.linalg.norm(last))
        nm = float(np.linalg.norm(mean))
        out.append(np.concatenate([last / max(nl, eps), mean / max(nm, eps)]))
    return out


def _unit(v):
    import numpy as np

    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n <= 1e-9:
        return None
    return v / n


def _spec_vectors_locked(state, digest, resolved):
    """Per-tool spec vectors plus the whitening stats from spec chunks.

    The frozen decoder's hidden features share a large common direction: raw
    cosines sit near 0.9 for every pair and rank near chance.  The transform
    (subtract the per-dimension mean of all spec-chunk features, divide by
    their std) is computed from the registry specs alone, so it needs no
    labels and no retraining when a tool is added.
    """
    cached = _SPEC_CACHE.get(digest)
    if cached is not None:
        _SPEC_CACHE.move_to_end(digest)
        return cached
    import numpy as np

    jobs = []
    texts = []
    for name in sorted(resolved):
        text = _spec_text(name, resolved[name])
        for chunk in _chunks(text):
            norm = normalize_text(chunk)
            if norm is None:
                continue
            jobs.append(name)
            texts.append(norm)
    out = {"vecs": {}, "mu": None, "sd": None}
    if texts:
        try:
            feats = _features_locked(state, texts)
        except Exception:
            feats = []
        if feats and len(feats) == len(jobs) and all(f is not None for f in feats):
            X = np.stack([np.asarray(f, dtype=np.float64) for f in feats])
            mu = X.mean(axis=0)
            sd = X.std(axis=0)
            sd = np.where(sd < 1e-9, 1.0, sd)
            accs = {}
            for name, f in zip(jobs, feats):
                u = _unit((np.asarray(f, dtype=np.float64) - mu) / sd)
                if u is None:
                    continue
                accs[name] = u if name not in accs else accs[name] + u
            for name, acc in accs.items():
                u = _unit(acc)
                if u is not None:
                    out["vecs"][name] = u
            out["mu"] = mu
            out["sd"] = sd
    _SPEC_CACHE[digest] = out
    while len(_SPEC_CACHE) > _SPEC_CACHE_LIMIT:
        _SPEC_CACHE.popitem(last=False)
    return out


def _raw_feature_locked(state, norm):
    """Raw 256-d feature for one normalized query (cached by normalized text)."""
    import numpy as np

    if norm in _QUERY_CACHE:
        _QUERY_CACHE.move_to_end(norm)
        return np.asarray(_QUERY_CACHE[norm], dtype=np.float64)
    try:
        feat = _features_locked(state, [norm])[0]
    except Exception:
        return None
    if feat is None:
        return None
    raw = np.asarray(feat, dtype=np.float64)
    if not math.isfinite(float(np.linalg.norm(raw))):
        return None
    _QUERY_CACHE[norm] = raw.tolist()
    while len(_QUERY_CACHE) > CACHE_SIZE:
        _QUERY_CACHE.popitem(last=False)
    return raw


def query_vector(text):
    """L2-normalised raw 256-d query feature, or None for unroutable text."""
    norm = normalize_text(text)
    if norm is None or _text_too_short(norm) or _text_too_long(norm) or _negated(norm):
        return None
    with _LOCK:
        state = _ensure_locked()
        if state is None:
            return None
        raw = _raw_feature_locked(state, norm)
        if raw is None:
            return None
        u = _unit(raw)
        if u is None:
            return None
        return u.tolist()


def spec_vector(name, spec):
    """Raw L2-normalised average of a spec's chunk features (diagnostic)."""
    texts = []
    for chunk in _chunks(_spec_text(name, spec)):
        norm = normalize_text(chunk)
        if norm is not None:
            texts.append(norm)
    if not texts:
        return None
    with _LOCK:
        state = _ensure_locked()
        if state is None:
            return None
        try:
            feats = _features_locked(state, texts)
        except Exception:
            return None
        acc = None
        for feat in feats:
            if feat is None:
                continue
            u = _unit(feat)
            if u is None:
                continue
            acc = u if acc is None else acc + u
        if acc is None:
            return None
        u = _unit(acc)
        return None if u is None else u.tolist()


def _scores_locked(state, text, tools):
    """Sorted [(score, tool)] for a request, or None when unroutable."""
    import numpy as np

    norm = normalize_text(text)
    if norm is None or _text_too_short(norm) or _text_too_long(norm) or _negated(norm):
        return None
    resolved = _resolve_tools(tools)
    if resolved is None or not resolved:
        return None
    digest = spec_digest(resolved)
    q_raw = _raw_feature_locked(state, norm)
    if q_raw is None:
        return None
    spec = _spec_vectors_locked(state, digest, resolved)
    vecs = spec["vecs"]
    if not vecs or spec["mu"] is None:
        return None
    q = _unit((q_raw - spec["mu"]) / spec["sd"])
    if q is None:
        return None
    return sorted(
        ((float(np.dot(q, v)), name) for name, v in vecs.items()),
        reverse=True,
    )


def _decide(text, tools):
    with _LOCK:
        state = _ensure_locked()
        if state is None:
            return None
        norm = normalize_text(text)
        resolved = _resolve_tools(tools)
        key = None
        if norm is not None and resolved:
            key = (spec_digest(resolved), norm)
            if key in _ROUTE_CACHE:
                _ROUTE_CACHE.move_to_end(key)
                res = _ROUTE_CACHE[key]
                return None if res is None else dict(res)
        scores = _scores_locked(state, text, tools)
        if not scores:
            res = None
        else:
            top_s, top = scores[0]
            runner = scores[1][0] if len(scores) > 1 else 0.0
            margin = top_s - runner
            if not (math.isfinite(top_s) and math.isfinite(margin)):
                res = None
            elif top_s < TAU1 or margin < TAU2:
                res = None
            else:
                res = {"tool": top, "confidence": top_s, "margin": margin}
        if key is not None:
            _ROUTE_CACHE[key] = res
            while len(_ROUTE_CACHE) > CACHE_SIZE:
                _ROUTE_CACHE.popitem(last=False)
        return None if res is None else dict(res)


def rank(text, tools=None, k=3):
    """Top-k [(tool, cosine)] without thresholds; [] when unroutable."""
    try:
        with _LOCK:
            state = _ensure_locked()
            if state is None:
                return []
            scores = _scores_locked(state, text, tools)
            if not scores:
                return []
            return [(name, float(score)) for score, name in scores[: int(k)]]
    except Exception:
        return []


def route(text, tools=None):
    """Zero-shot route a request to {"tool", "confidence", "margin"} or None.

    Abstains when the checkpoint is missing, text is empty/short/long/negated,
    the registry is unusable, or the best whitened spec cosine is below TAU1
    or its margin over the runner-up is below TAU2.  ``confidence`` is the
    cosine similarity, ``margin`` is top1 - top2.  Never raises on serving
    input.
    """
    try:
        return _decide(text, tools)
    except Exception:
        return None
