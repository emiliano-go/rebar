"""Small vision heads over frozen encoder features (Rust organ, Python fallback).

The encoder (SigLIP2 / DINOv2 / CLIP) is frozen and its embeddings are cached
by the caller.  This module trains and runs the heads that sit on top:

* :class:`VisionProbe` - linear (ridge) or MLP classifier.
* :class:`CrossAttentionHead` - question query attends over image patch
  tokens and OCR tokens, then classifies the pooled context.
* :func:`similarity` - image-text cosine matrix for alignment / retrieval.
* :func:`concept_scores` - multi-concept bank scoring.

``REBAR_VISION_HEAD`` selects the backend: ``rust`` (the ``rebar-organ``
cdylib through ctypes), ``python`` (NumPy, only when asked for by name: it checks the Rust one), ``auto`` (Rust; the
library is built, else Python), or ``off``.  The Rust and Python heads share
one exported parameter layout, so weights fitted on either side run on the
other; ``tests/test_visual_head.py`` checks that parity.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import ctypes
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
HEAD_ENV = "REBAR_VISION_HEAD"

_LOCK = threading.Lock()
_LIB_STATE: Dict[str, Any] = {"checked": False, "lib": None}

HEAD_LINEAR = 0
HEAD_MLP = 1


# ---------------------------------------------------------------------------
# backend selection
# ---------------------------------------------------------------------------
def _lib_candidates() -> Sequence[str]:
    return (
        os.environ.get("REBAR_ORGAN_LIB", "").strip(),
        str(_ROOT / "organ-rs" / "target" / "release" / "librebar_organ.so"),
        str(_ROOT / "organ-rs" / "target" / "debug" / "librebar_organ.so"),
    )


def _load_lib():
    with _LOCK:
        if _LIB_STATE["checked"]:
            return _LIB_STATE["lib"]
        _LIB_STATE["checked"] = True
        for cand in _lib_candidates():
            if not cand or not os.path.exists(cand):
                continue
            lib = ctypes.CDLL(cand)
            _configure(lib)
            _LIB_STATE["lib"] = lib
            break
        return _LIB_STATE["lib"]


def _configure(lib) -> None:
    f32p = ctypes.POINTER(ctypes.c_float)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    vp = ctypes.c_void_p
    lib.rb_vision_classifier_new.restype = vp
    lib.rb_vision_classifier_new.argtypes = [
        ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_float, ctypes.c_size_t, ctypes.c_float, ctypes.c_uint64]
    lib.rb_vision_classifier_fit.restype = ctypes.c_int
    lib.rb_vision_classifier_fit.argtypes = [vp, f32p, u32p, ctypes.c_size_t]
    lib.rb_vision_classifier_predict.restype = ctypes.c_int
    lib.rb_vision_classifier_predict.argtypes = [vp, f32p, ctypes.c_size_t, f32p]
    lib.rb_vision_classifier_export.restype = ctypes.c_size_t
    lib.rb_vision_classifier_export.argtypes = [vp, f32p, ctypes.c_size_t]
    lib.rb_vision_classifier_import.restype = ctypes.c_int
    lib.rb_vision_classifier_import.argtypes = [vp, f32p, ctypes.c_size_t]
    lib.rb_vision_classifier_free.restype = None
    lib.rb_vision_classifier_free.argtypes = [vp]

    lib.rb_vision_xattn_new.restype = vp
    lib.rb_vision_xattn_new.argtypes = [
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_float, ctypes.c_size_t, ctypes.c_float, ctypes.c_uint64]
    lib.rb_vision_xattn_fit.restype = ctypes.c_int
    lib.rb_vision_xattn_fit.argtypes = [
        vp, f32p, f32p, u32p, u32p, ctypes.c_size_t, ctypes.c_size_t]
    lib.rb_vision_xattn_predict.restype = ctypes.c_int
    lib.rb_vision_xattn_predict.argtypes = [
        vp, f32p, f32p, u32p, ctypes.c_size_t, ctypes.c_size_t, f32p]
    lib.rb_vision_xattn_export.restype = ctypes.c_size_t
    lib.rb_vision_xattn_export.argtypes = [vp, f32p, ctypes.c_size_t]
    lib.rb_vision_xattn_import.restype = ctypes.c_int
    lib.rb_vision_xattn_import.argtypes = [vp, f32p, ctypes.c_size_t]
    lib.rb_vision_xattn_free.restype = None
    lib.rb_vision_xattn_free.argtypes = [vp]

    lib.rb_vision_similarity.restype = ctypes.c_int
    lib.rb_vision_similarity.argtypes = [
        f32p, ctypes.c_size_t, f32p, ctypes.c_size_t, ctypes.c_size_t, f32p]
    lib.rb_vision_concept_scores.restype = ctypes.c_int
    lib.rb_vision_concept_scores.argtypes = [
        f32p, ctypes.c_size_t, f32p, ctypes.c_size_t, ctypes.c_size_t, f32p]
    lib.rb_vision_cca_fit.restype = ctypes.c_int
    lib.rb_vision_cca_fit.argtypes = [
        f32p, f32p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_float, f32p, f32p, f32p]


def resolve_backend(requested: Optional[str] = None) -> str:
    """'rust' or 'python' for this process, honouring ``REBAR_VISION_HEAD``."""
    req = (requested or os.environ.get(HEAD_ENV, "") or "auto").strip().lower()
    if req in ("0", "off", "false", "none", "no"):
        return "off"
    if req in ("python", "py", "numpy"):
        return "python"
    if req in ("rust", "rs", "native"):
        if _load_lib() is None:
            raise RuntimeError(
                "REBAR_VISION_HEAD=rust but librebar_organ.so is not built; "
                "run cargo build --release --manifest-path organ-rs/Cargo.toml")
        return "rust"
    if _load_lib() is None:
        raise RuntimeError("librebar_organ.so is not built; run cargo build --release "
                           "--manifest-path organ-rs/Cargo.toml")
    return "rust"


def backend_status() -> Dict[str, Any]:
    lib = _load_lib()
    return {"env": os.environ.get(HEAD_ENV, "auto"),
            "resolved": resolve_backend(),
            "rust_lib": bool(lib),
            "lib_path": next((c for c in _lib_candidates()
                              if c and os.path.exists(c)), None)}


def _f32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _f32p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _u32(a: Any) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.uint32))


def _u32p(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))


def _softmax(v: np.ndarray) -> np.ndarray:
    v = v - v.max()
    e = np.exp(v)
    return e / (e.sum() or 1.0)


# ---------------------------------------------------------------------------
# linear / MLP probe
# ---------------------------------------------------------------------------
class VisionProbe:
    """Linear (ridge) or MLP probe on frozen features.

    ``backend='auto'`` follows ``REBAR_VISION_HEAD``.  Weights use one layout
    on both backends: linear ``w[C,D] b[C]``; MLP ``w1[H,D] b1[H] w2[C,H] b2[C]``.
    """

    def __init__(self, dim: int, classes: int, kind: str = "linear",
                 hidden: int = 128, l2: float = 1e-3, epochs: int = 40,
                 lr: float = 0.01, seed: int = 0, backend: Optional[str] = None):
        self.dim = int(dim)
        self.classes = int(classes)
        self.kind = 0 if kind == "linear" else 1
        self.hidden = int(hidden) if self.kind == HEAD_MLP else 0
        self.l2, self.epochs, self.lr, self.seed = float(l2), int(epochs), float(lr), int(seed)
        self.backend = resolve_backend(backend)
        if self.backend == "off":
            self.backend = "python"
        self._lib = _load_lib() if self.backend == "rust" else None
        self._handle = None
        self.params: Dict[str, np.ndarray] = {}
        if self.backend == "rust":
            self._handle = self._lib.rb_vision_classifier_new(
                self.kind, self.dim, self.classes, self.hidden,
                self.l2, self.epochs, self.lr, self.seed)
            if not self._handle:
                raise RuntimeError("rb_vision_classifier_new returned null")

    # -- lifecycle -------------------------------------------------------
    def close(self) -> None:
        if self._handle:
            self._lib.rb_vision_classifier_free(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            _fell_back()
            pass

    def param_len(self) -> int:
        if self.kind == HEAD_MLP:
            return self.dim * self.hidden + self.hidden + self.hidden * self.classes + self.classes
        return self.classes * self.dim + self.classes

    # -- fit / predict ---------------------------------------------------
    def fit(self, x: np.ndarray, y: np.ndarray) -> "VisionProbe":
        x = _f32(x).reshape(-1, self.dim)
        y = _u32(y).reshape(-1)
        if self.backend == "rust":
            rc = self._lib.rb_vision_classifier_fit(
                self._handle, _f32p(x), _u32p(y), len(y))
            if rc != 0:
                raise RuntimeError(f"rb_vision_classifier_fit -> {rc}")
        elif self.kind == HEAD_MLP:
            self._fit_mlp_py(x, y)
        else:
            self._fit_ridge_py(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = _f32(x).reshape(-1, self.dim)
        out = np.zeros((len(x), self.classes), dtype=np.float32)
        if self.backend == "rust":
            rc = self._lib.rb_vision_classifier_predict(
                self._handle, _f32p(x), len(x), _f32p(out))
            if rc != 0:
                raise RuntimeError(f"rb_vision_classifier_predict -> {rc}")
            return out
        if self.kind == HEAD_MLP:
            h = np.maximum(0.0, x @ self.params["w1"].T + self.params["b1"])
            logits = h @ self.params["w2"].T + self.params["b2"]
        else:
            logits = x @ self.params["w1"].T + self.params["b1"]
        logits = logits - logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)

    def export(self) -> np.ndarray:
        n = self.param_len()
        if self.backend == "rust":
            buf = np.zeros(n, dtype=np.float32)
            got = self._lib.rb_vision_classifier_export(
                self._handle, _f32p(buf), n)
            return buf[:got].copy()
        if self.kind == HEAD_MLP:
            return np.concatenate([self.params[k].ravel() for k in ("w1", "b1", "w2", "b2")])
        return np.concatenate([self.params["w1"].ravel(), self.params["b1"].ravel()])

    def load(self, params: np.ndarray) -> "VisionProbe":
        params = _f32(params).ravel()
        if self.backend == "rust":
            rc = self._lib.rb_vision_classifier_import(
                self._handle, _f32p(params), len(params))
            if rc != 0:
                raise RuntimeError(f"rb_vision_classifier_import -> {rc}")
            return self
        pos = 0
        def take(n):
            nonlocal pos
            v = params[pos:pos + n].copy()
            pos += n
            return v
        if self.kind == HEAD_MLP:
            self.params = {
                "w1": take(self.dim * self.hidden).reshape(self.hidden, self.dim),
                "b1": take(self.hidden),
                "w2": take(self.hidden * self.classes).reshape(self.classes, self.hidden),
                "b2": take(self.classes),
            }
        else:
            self.params = {
                "w1": take(self.classes * self.dim).reshape(self.classes, self.dim),
                "b1": take(self.classes),
            }
        return self

    # -- numpy training --------------------------------------------------
    def _fit_ridge_py(self, x: np.ndarray, y: np.ndarray) -> None:
        n, d = x.shape
        xa = np.concatenate([x, np.ones((n, 1), dtype=np.float32)], axis=1)
        ata = xa.T @ xa
        lam = np.eye(d + 1, dtype=np.float32) * self.l2
        lam[-1, -1] = 1e-6
        onehot = np.zeros((n, self.classes), dtype=np.float32)
        onehot[np.arange(n), y] = 1.0
        w = np.linalg.solve(ata + lam, xa.T @ onehot)
        self.params = {"w1": w[:d].T.copy(), "b1": w[d].copy()}

    def _fit_mlp_py(self, x: np.ndarray, y: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        h, c, d = self.hidden, self.classes, self.dim
        w1 = rng.normal(0, np.sqrt(2.0 / d), (h, d)).astype(np.float32)
        b1 = np.zeros(h, dtype=np.float32)
        w2 = rng.normal(0, np.sqrt(2.0 / h), (c, h)).astype(np.float32)
        b2 = np.zeros(c, dtype=np.float32)
        ms = [np.zeros_like(p) for p in (w1, b1, w2, b2)]
        vs = [np.zeros_like(p) for p in (w1, b1, w2, b2)]
        b1m, b2m, eps = 0.9, 0.999, 1e-8
        batch = min(64, len(x))
        step = 0
        for _epoch in range(self.epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), batch):
                idx = order[start:start + batch]
                xb, yb = x[idx], y[idx]
                pre = xb @ w1.T + b1
                hid = np.maximum(0.0, pre)
                logits = hid @ w2.T + b2
                logits -= logits.max(axis=1, keepdims=True)
                e = np.exp(logits)
                probs = e / e.sum(axis=1, keepdims=True)
                onehot = np.zeros_like(probs)
                onehot[np.arange(len(yb)), yb] = 1.0
                dlogits = (probs - onehot) / len(yb)
                gw2 = dlogits.T @ hid
                gb2 = dlogits.sum(0)
                dhid = dlogits @ w2
                dpre = dhid * (pre > 0)
                gw1 = dpre.T @ xb
                gb1 = dpre.sum(0)
                step += 1
                bc1, bc2 = 1 - b1m ** step, 1 - b2m ** step
                for p, g, m, v in zip((w1, b1, w2, b2), (gw1, gb1, gw2, gb2), ms, vs):
                    m *= b1m
                    m += (1 - b1m) * g
                    v *= b2m
                    v += (1 - b2m) * g * g
                    p -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + eps)
                    p *= 1 - self.lr * self.l2
        self.params = {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def save_probe(probe: VisionProbe, path: str, labels: Sequence[str]) -> None:
    """Persist a probe and the label order it was trained for."""
    np.savez(path, params=probe.export())
    meta = {"dim": probe.dim, "classes": probe.classes,
            "kind": "linear" if probe.kind == HEAD_LINEAR else "mlp",
            "hidden": probe.hidden, "labels": [str(x) for x in labels]}
    with open(path + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)


def load_probe(path: str, labels: Sequence[str],
               backend: Optional[str] = None) -> Optional[VisionProbe]:
    """A saved probe, or None when it was trained for other labels. A broken one raises."""
    with open(path + ".json", encoding="utf-8") as fh:
        meta = json.load(fh)
    if [str(x) for x in (meta.get("labels") or [])] != [str(x) for x in labels]:
        return None
    probe = VisionProbe(int(meta["dim"]), int(meta["classes"]),
                        kind=meta.get("kind", "linear"),
                        hidden=int(meta.get("hidden", 128)),
                        backend=backend)
    with np.load(path) as data:
        probe.load(data["params"])
    return probe


# ---------------------------------------------------------------------------
# cross-attention head
# ---------------------------------------------------------------------------
class CrossAttentionHead:
    """Question query cross-attends over image patch and OCR tokens.

    ``q = Wq q_in + bq``; ``k_t = Wk x_t + bk``, ``v_t = Wv x_t + bv``;
    ``a = softmax(q.k_t / sqrt(d))``; ``pre = sum a_t v_t``;
    ``c = Wo pre + bo``; ``logits = Wc [q; c] + bc``.
    """

    def __init__(self, dq: int, dk: int, classes: int, d: int = 64,
                 l2: float = 1e-4, epochs: int = 12, lr: float = 0.01,
                 seed: int = 0, backend: Optional[str] = None):
        self.dq, self.dk, self.d = int(dq), int(dk), int(d)
        self.classes = int(classes)
        self.l2, self.epochs, self.lr, self.seed = float(l2), int(epochs), float(lr), int(seed)
        self.backend = resolve_backend(backend)
        if self.backend == "off":
            self.backend = "python"
        self._lib = _load_lib() if self.backend == "rust" else None
        self._handle = None
        self.params: Dict[str, np.ndarray] = {}
        if self.backend == "rust":
            self._handle = self._lib.rb_vision_xattn_new(
                self.dq, self.dk, self.d, self.classes,
                self.l2, self.epochs, self.lr, self.seed)
            if not self._handle:
                raise RuntimeError("rb_vision_xattn_new returned null")
        else:
            self._init_py()

    def close(self) -> None:
        if self._handle:
            self._lib.rb_vision_xattn_free(self._handle)
            self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            _fell_back()
            pass

    def _init_py(self) -> None:
        rng = np.random.default_rng(self.seed)
        d, dq, dk, c = self.d, self.dq, self.dk, self.classes
        s = np.sqrt(1.0 / d)
        self.params = {
            "wq": rng.normal(0, s, (d, dq)).astype(np.float32),
            "bq": np.zeros(d, dtype=np.float32),
            "wk": rng.normal(0, s, (d, dk)).astype(np.float32),
            "bk": np.zeros(d, dtype=np.float32),
            "wv": rng.normal(0, s, (d, dk)).astype(np.float32),
            "bv": np.zeros(d, dtype=np.float32),
            "wo": np.eye(d, dtype=np.float32),
            "bo": np.zeros(d, dtype=np.float32),
            "wc": rng.normal(0, np.sqrt(1.0 / (2 * d)), (c, 2 * d)).astype(np.float32),
            "bc": np.zeros(c, dtype=np.float32),
        }

    def param_len(self) -> int:
        return (self.d * self.dq + self.d + self.d * self.dk + self.d
                + self.d * self.dk + self.d + self.d * self.d + self.d
                + self.classes * 2 * self.d + self.classes)

    _ORDER = ("wq", "bq", "wk", "bk", "wv", "bv", "wo", "bo", "wc", "bc")

    def fit(self, q: np.ndarray, tokens: np.ndarray, counts: np.ndarray,
            labels: np.ndarray, max_tokens: int) -> "CrossAttentionHead":
        q = _f32(q).reshape(-1, self.dq)
        tokens = _f32(tokens).reshape(-1, max_tokens * self.dk)
        counts = _u32(counts).reshape(-1)
        labels = _u32(labels).reshape(-1)
        if self.backend == "rust":
            rc = self._lib.rb_vision_xattn_fit(
                self._handle, _f32p(q), _f32p(tokens), _u32p(counts),
                _u32p(labels), len(labels), int(max_tokens))
            if rc != 0:
                raise RuntimeError(f"rb_vision_xattn_fit -> {rc}")
        else:
            self._fit_py(q, tokens.reshape(-1, int(max_tokens), self.dk),
                         counts, labels, int(max_tokens))
        return self

    def predict(self, q: np.ndarray, tokens: np.ndarray, counts: np.ndarray,
                max_tokens: int) -> np.ndarray:
        q = _f32(q).reshape(-1, self.dq)
        tokens = _f32(tokens).reshape(-1, max_tokens * self.dk)
        counts = _u32(counts).reshape(-1)
        out = np.zeros((len(q), self.classes), dtype=np.float32)
        if self.backend == "rust":
            rc = self._lib.rb_vision_xattn_predict(
                self._handle, _f32p(q), _f32p(tokens), _u32p(counts),
                len(q), int(max_tokens), _f32p(out))
            if rc != 0:
                raise RuntimeError(f"rb_vision_xattn_predict -> {rc}")
            return out
        tok3 = tokens.reshape(-1, max_tokens, self.dk)
        for i in range(len(q)):
            t = int(counts[i])
            if t <= 0 or t > max_tokens:
                out[i] = 1.0 / self.classes
                continue
            _cache, probs = self._forward_py(q[i], tok3[i, :t])
            out[i] = probs
        return out

    def export(self) -> np.ndarray:
        if self.backend == "rust":
            n = self.param_len()
            buf = np.zeros(n, dtype=np.float32)
            got = self._lib.rb_vision_xattn_export(self._handle, _f32p(buf), n)
            return buf[:got].copy()
        return np.concatenate([self.params[k].ravel() for k in self._ORDER])

    def load(self, params: np.ndarray) -> "CrossAttentionHead":
        params = _f32(params).ravel()
        if self.backend == "rust":
            rc = self._lib.rb_vision_xattn_import(
                self._handle, _f32p(params), len(params))
            if rc != 0:
                raise RuntimeError(f"rb_vision_xattn_import -> {rc}")
            return self
        shapes = {"wq": (self.d, self.dq), "bq": (self.d,),
                  "wk": (self.d, self.dk), "bk": (self.d,),
                  "wv": (self.d, self.dk), "bv": (self.d,),
                  "wo": (self.d, self.d), "bo": (self.d,),
                  "wc": (self.classes, 2 * self.d), "bc": (self.classes,)}
        pos = 0
        for k in self._ORDER:
            n = int(np.prod(shapes[k]))
            self.params[k] = params[pos:pos + n].reshape(shapes[k]).copy()
            pos += n
        return self

    # -- numpy forward / backward ---------------------------------------
    def _forward_py(self, q_in: np.ndarray, tok: np.ndarray):
        p = self.params
        d = self.d
        q = p["wq"] @ q_in + p["bq"]
        k = tok @ p["wk"].T + p["bk"]
        v = tok @ p["wv"].T + p["bv"]
        s = (k @ q) / np.sqrt(d)
        a = _softmax(s.astype(np.float64)).astype(np.float32)
        pre = a @ v
        c = p["wo"] @ pre + p["bo"]
        z = np.concatenate([q, c])
        logits = p["wc"] @ z + p["bc"]
        probs = _softmax(logits.astype(np.float64)).astype(np.float32)
        cache = {"q": q, "k": k, "v": v, "a": a, "pre": pre, "c": c,
                 "z": z, "probs": probs, "tok": tok, "q_in": q_in}
        return cache, probs

    def _fit_py(self, q: np.ndarray, tokens: np.ndarray, counts: np.ndarray,
                labels: np.ndarray, max_tokens: int) -> None:
        rng = np.random.default_rng(self.seed ^ 0x9E3779B97F4A7C15)
        ms = {k: np.zeros_like(v) for k, v in self.params.items()}
        vs = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        batch = min(16, len(labels))
        step = 0
        scale = 1.0 / np.sqrt(self.d)
        for _epoch in range(self.epochs):
            order = rng.permutation(len(labels))
            for start in range(0, len(labels), batch):
                idx = order[start:start + batch]
                grads = {k: np.zeros_like(v) for k, v in self.params.items()}
                used = 0
                for i in idx:
                    t = int(counts[i])
                    if t <= 0 or t > max_tokens:
                        continue
                    used += 1
                    cache, probs = self._forward_py(q[i], tokens[i, :t])
                    self._backward_py(cache, int(labels[i]), grads)
                if not used:
                    continue
                step += 1
                bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
                for k in self._ORDER:
                    g = grads[k] / used
                    ms[k] = b1 * ms[k] + (1 - b1) * g
                    vs[k] = b2 * vs[k] + (1 - b2) * g * g
                    self.params[k] -= self.lr * (ms[k] / bc1) / (np.sqrt(vs[k] / bc2) + eps)
                    self.params[k] *= 1 - self.lr * self.l2

    def _backward_py(self, cache, label: int, grads) -> None:
        p = self.params
        d, t = self.d, len(cache["a"])
        scale = 1.0 / np.sqrt(d)
        probs = cache["probs"].astype(np.float64)
        dlogits = probs.copy()
        dlogits[label] -= 1.0
        z, pre, a, q = cache["z"], cache["pre"], cache["a"], cache["q"]
        tok, q_in = cache["tok"], cache["q_in"]
        grads["bc"] += dlogits
        grads["wc"] += np.outer(dlogits, z)
        dz = p["wc"].T @ dlogits
        gq = dz[:d].copy()
        dc = dz[d:]
        grads["bo"] += dc
        grads["wo"] += np.outer(dc, pre)
        dpre = p["wo"].T @ dc
        da = np.array([dpre @ cache["v"][ti] for ti in range(t)])
        asum = float(a @ da)
        ds = a * (da - asum)
        dk = np.outer(ds * scale, q)
        gq += (ds[:, None] * cache["k"]).sum(axis=0) * scale
        dv = a[:, None] * dpre[None, :]
        grads["wq"] += np.outer(gq, q_in)
        grads["bq"] += gq
        grads["wk"] += dk.T @ tok
        grads["bk"] += dk.sum(axis=0)
        grads["wv"] += dv.T @ tok
        grads["bv"] += dv.sum(axis=0)


# ---------------------------------------------------------------------------
# similarity / concept bank / metrics
# ---------------------------------------------------------------------------
def similarity(img: np.ndarray, txt: np.ndarray) -> np.ndarray:
    """Cosine matrix ``[n_img, n_txt]`` for L2-normalized or raw rows."""
    a = _f32(img)
    b = _f32(txt)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    lib = _load_lib() if resolve_backend() == "rust" else None
    out = np.zeros((len(a), len(b)), dtype=np.float32)
    if lib is not None:
        rc = lib.rb_vision_similarity(
            _f32p(a), len(a), _f32p(b), len(b), a.shape[1], _f32p(out))
        if rc == 0:
            return out
    return (a @ b.T).astype(np.float32)


def concept_scores(x: np.ndarray, concepts: np.ndarray) -> np.ndarray:
    """Multi-concept bank scoring ``cos(x_i, concept_j)``."""
    return similarity(x, concepts)


class CCAlignment:
    """Image-to-text alignment head: `Wx = Cxx^-1 Cxy` with shrinkage.

    Scores a pair as the cosine between `(x - mx) @ Wx` and `y - my`, so the
    image side is projected into the text space. Fitting is a Rust kernel when
    the organ library is built, otherwise the same solve in NumPy.
    """

    def __init__(self, dx: int, dy: int, shrinkage: float = 1e-2,
                 backend: Optional[str] = None):
        self.dx, self.dy = int(dx), int(dy)
        self.shrinkage = float(shrinkage)
        self.backend = resolve_backend(backend)
        if self.backend == "off":
            self.backend = "python"
        self.wx: Optional[np.ndarray] = None
        self.mx: Optional[np.ndarray] = None
        self.my: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "CCAlignment":
        x = _f32(x).reshape(-1, self.dx)
        y = _f32(y).reshape(-1, self.dy)
        n = len(x)
        lib = _load_lib() if self.backend == "rust" else None
        if lib is not None:
            wx = np.zeros(self.dx * self.dy, dtype=np.float32)
            mx = np.zeros(self.dx, dtype=np.float32)
            my = np.zeros(self.dy, dtype=np.float32)
            rc = lib.rb_vision_cca_fit(
                _f32p(x), _f32p(y), n, self.dx, self.dy, self.shrinkage,
                _f32p(wx), _f32p(mx), _f32p(my))
            if rc != 0:
                raise RuntimeError(f"rb_vision_cca_fit -> {rc}")
            self.wx = wx.reshape(self.dx, self.dy)
            self.mx, self.my = mx, my
            return self
        self.mx = x.mean(0)
        self.my = y.mean(0)
        xx = (x - self.mx).T @ (x - self.mx) / max(1, n)
        xy = (x - self.mx).T @ (y - self.my) / max(1, n)
        reg = self.shrinkage * float(np.trace(xx)) / max(1, self.dx)
        self.wx = np.linalg.solve(
            xx + reg * np.eye(self.dx, dtype=np.float32), xy).astype(np.float32)
        return self

    def transform_image(self, x: np.ndarray) -> np.ndarray:
        x = _f32(x).reshape(-1, self.dx)
        return (x - self.mx) @ self.wx

    def transform_text(self, y: np.ndarray) -> np.ndarray:
        y = _f32(y).reshape(-1, self.dy)
        return y - self.my

    def score(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Cosine matrix between projected images and centered texts."""
        return similarity(self.transform_image(x), self.transform_text(y))

    def param_len(self) -> int:
        return int(self.wx.size + self.mx.size + self.my.size)


def retrieval_metrics(scores: np.ndarray, positive: Sequence[int]) -> Dict[str, float]:
    """Image-to-text R@1/R@5/R@10 and mAP for a similarity matrix."""
    scores = np.asarray(scores, dtype=np.float64)
    ranks = []
    aps = []
    for i, pos in enumerate(positive):
        order = np.argsort(-scores[i], kind="stable")
        rank = int(np.flatnonzero(order == int(pos))[0]) + 1
        ranks.append(rank)
        aps.append(1.0 / rank)
    ranks = np.asarray(ranks)
    return {
        "n": int(len(ranks)),
        "r@1": round(float((ranks <= 1).mean()), 4),
        "r@5": round(float((ranks <= 5).mean()), 4),
        "r@10": round(float((ranks <= 10).mean()), 4),
        "median_rank": int(np.median(ranks)),
        "map": round(float(np.mean(aps)), 4),
    }


def top1(probs: np.ndarray, labels: np.ndarray) -> float:
    pred = np.asarray(probs).argmax(axis=1)
    return round(float((pred == np.asarray(labels)).mean()), 4)


def top5(probs: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-np.asarray(probs), axis=1)[:, :5]
    return round(float(np.mean([int(l) in row for l, row in zip(labels, order)])), 4)
