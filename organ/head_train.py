"""Training backends for the semantic routing head.

Three interchangeable implementations of the same linear-softmax + Adam fit
that ``organ/semantic_autotrain.py`` runs:

  * ``train_rust``  - core-rs ``rb_train_head`` through ctypes (the fast
    path; the Rust kernel keeps frozen class rows constant and only trains
    the rows a new tool actually adds).
  * ``train_numpy`` - a vectorized NumPy port of the same algorithm, used
    when the Rust library is not built and torch is unavailable.
  * the torch path stays in ``semantic_autotrain._train_head_frozen`` so the
    historical behaviour (and its GPU variant) is unchanged.

``rust_available`` only reports whether the shared library can be loaded;
callers keep their own fallback policy. All backends return the same dict:
``{"W", "b", "mu", "sd", "classes"}`` with float32 arrays.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import ctypes
import os

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LIB = os.path.join(_REPO, "core-rs", "target", "release",
                          "librebar_core.so")
_LIB = None
_LIB_ERR = None


def _load_lib():
    """The core-rs shared library, or None when it is not built/loadable."""
    global _LIB, _LIB_ERR
    if _LIB is not None:
        return _LIB or None
    path = os.environ.get("REBAR_CORE_RS_LIB") or DEFAULT_LIB
    try:
        lib = ctypes.CDLL(path)
        fn = lib.rb_train_head
        fn.restype = ctypes.c_int
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        _LIB = lib
    except Exception as exc:  # not built here, or an older library
        _LIB_ERR = str(exc)
        _LIB = False
    return _LIB or None


def rust_available():
    """True when core-rs exposes rb_train_head."""
    return _load_lib() is not None


def rust_error():
    """Why the Rust path is unavailable (None when it is)."""
    _load_lib()
    return _LIB_ERR


def threads_default():
    """Threads the Rust kernel should use: all available cores."""
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        _fell_back()
        return os.cpu_count() or 1


def _init_head(d, n_classes, seed):
    """Torch-compatible init distribution for nn.Linear (kaiming uniform).

    The draw itself is NumPy's, so the Rust/NumPy backends are deterministic
    but not bit-identical to torch's MT19937 stream.
    """
    rng = np.random.RandomState(int(seed))
    bound = 1.0 / np.sqrt(float(d))
    W = rng.uniform(-bound, bound, size=(n_classes, d)).astype(np.float32)
    b = rng.uniform(-bound, bound, size=(n_classes,)).astype(np.float32)
    return W, b


def _f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _f64(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64))


def _prepare(X, y, classes, mu, sd, frozen):
    X = _f32(X)
    mu = _f32(mu)
    sd = _f32(sd)
    cls_idx = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_idx[c] for c in y], dtype=np.uint32)
    fidx = np.zeros(0, dtype=np.uint32)
    fW = np.zeros((0, X.shape[1]), dtype=np.float32)
    fb = np.zeros(0, dtype=np.float32)
    if frozen is not None and len(frozen.get("idx", [])):
        fidx = np.ascontiguousarray(frozen["idx"], dtype=np.uint32)
        fW = _f32(frozen["W"])
        fb = _f32(frozen["b"])
    return X, mu, sd, y_idx, fidx, fW, fb


def train_rust(X, y, classes, mu, sd, steps, lr, wd, seed,
               weights=None, frozen=None, threads=0):
    """Train the head through core-rs; same contract as the torch path."""
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("core-rs rb_train_head is not available: %s" % _LIB_ERR)
    X, mu, sd, y_idx, fidx, fW, fb = _prepare(X, y, classes, mu, sd, frozen)
    n, d = X.shape
    C = len(classes)
    W0, b0 = _init_head(d, C, seed)
    W = np.ascontiguousarray(W0.copy())
    b = np.ascontiguousarray(b0.copy())
    wt = None
    if weights is not None:
        wt = _f32(weights)

    def ptr(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def uptr(a):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

    rc = lib.rb_train_head(
        ptr(X), n, d, uptr(y_idx), ptr(mu), ptr(sd),
        int(steps), float(lr), float(wd),
        ptr(wt) if wt is not None else None,
        uptr(fidx) if len(fidx) else None, len(fidx),
        ptr(fW) if len(fidx) else None, ptr(fb) if len(fidx) else None,
        ptr(W0), ptr(b0), C,
        ptr(W), ptr(b),
        int(threads) if threads and threads > 0 else 0,
    )
    if rc != 0:
        raise RuntimeError("rb_train_head failed with %d" % rc)
    return {"W": W, "b": b, "mu": mu, "sd": sd, "classes": list(classes)}


def train_numpy(X, y, classes, mu, sd, steps, lr, wd, seed,
                weights=None, frozen=None):
    """Vectorized NumPy port of the same Adam fit (no torch, no Rust)."""
    X, mu, sd, y_idx, fidx, fW, fb = _prepare(X, y, classes, mu, sd, frozen)
    n, d = X.shape
    C = len(classes)
    xs = _f32((X - mu) / sd)
    W, b = _init_head(d, C, seed)
    if len(fidx):
        W[fidx] = fW
        b[fidx] = fb
    mask = np.zeros(C, dtype=bool)
    mask[fidx] = True
    rows = np.where(~mask)[0]
    k = len(rows)
    if k == 0:
        return {"W": W.astype(np.float32), "b": b.astype(np.float32),
                "mu": mu, "sd": sd, "classes": list(classes)}
    if mask.any():
        lf = xs @ W[mask].T + b[mask]
        mf = lf.max(1)
        Sf = np.exp(lf - mf[:, None]).sum(1)
    else:
        mf = np.zeros(n, dtype=np.float32)
        Sf = np.zeros(n, dtype=np.float32)
    wt = W[rows].copy()
    bt = b[rows].copy()
    mW = np.zeros_like(wt)
    vW = np.zeros_like(wt)
    mb = np.zeros_like(bt)
    vb = np.zeros_like(bt)
    b1, b2, eps = 0.9, 0.999, 1e-8
    local = np.full(C, -1, dtype=np.int64)
    local[rows] = np.arange(k)
    y_local = local[y_idx]
    has_frozen = bool(mask.any())
    weight_rows = (np.ones(C, dtype=np.float32) if weights is None
                   else _f32(weights))
    row_w = weight_rows[y_idx] / n
    for step in range(int(steps)):
        lt = xs @ wt.T + bt
        if has_frozen:
            m = np.maximum(mf, lt.max(1))
            et = np.exp(lt - m[:, None])
            denom = np.exp(mf - m) * Sf + et.sum(1)
        else:
            m = lt.max(1)
            et = np.exp(lt - m[:, None])
            denom = et.sum(1)
        dl = et / denom[:, None]
        hit = y_local >= 0
        dl[np.arange(n)[hit], y_local[hit]] -= 1.0
        dl *= row_w[:, None]
        dW = dl.T @ xs
        db = dl.sum(0)
        dW += wd * wt
        db += wd * bt
        mW = b1 * mW + (1 - b1) * dW
        vW = b2 * vW + (1 - b2) * dW * dW
        mb = b1 * mb + (1 - b1) * db
        vb = b2 * vb + (1 - b2) * db * db
        bc1 = 1 - b1 ** (step + 1)
        bc2 = 1 - b2 ** (step + 1)
        wt -= lr * (mW / bc1) / (np.sqrt(vW / bc2) + eps)
        bt -= lr * (mb / bc1) / (np.sqrt(vb / bc2) + eps)
    W[rows] = wt
    b[rows] = bt
    return {"W": W.astype(np.float32), "b": b.astype(np.float32),
            "mu": mu, "sd": sd, "classes": list(classes)}
