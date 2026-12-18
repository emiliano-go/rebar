"""Pilot phase 1: feature extraction for the learned routing head.

Feature spec is fixed to match research/jepa/probe/probe.py exactly:

  prompt          [EOT=256] + utf-8(text) + b"\\ntool> "
  hook            model.norm (pre-norm last-layer residual stream), h: (T, 128)
  representation  h[-1] — the final prompt position, 128 floats

The checkpoint is models/rebar-intent-v3d.pt loaded through model/loader.py
load_arm. Cached features live in research/jepa/pilot/features.npz together
with the file hashes and an ordered text hash of each split.

Run (from the repo root):
    taskset -c 2 env OMP_NUM_THREADS=1 .venv/bin/python research/jepa/pilot/features.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MODEL_DIR = os.path.join(REPO, "model")
if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from organ.semantic_route import (
    MAX_TEXT_BYTES,
    NORMALIZATION_VERSION,
    normalize_text,
)

import numpy as np
import torch

torch.set_num_threads(1)

EOT = 256
TOOL_PREFIX = list(b"\ntool> ")
DATA = os.path.join(REPO, "research", "jepa", "data")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "features.npz")
CKPT = os.path.join(REPO, "models", "rebar-intent-v3d.pt")


def read_rows(name: str) -> list[dict]:
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_texts(texts: list[str]) -> str:
    """Ordered hash of a split, so a cache can be tied to its exact rows."""
    h = hashlib.sha256()
    for t in texts:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()


class Capture:
    """Forward hook on model.norm, capturing the pre-norm residual (T, 128)."""

    def __init__(self, model):
        self.h = None
        self.handle = model.norm.register_forward_hook(self._hook)

    def _hook(self, mod, inp, out):
        self.h = inp[0].detach()

    def close(self):
        self.handle.remove()


def load_decoder(model=None):
    """Load the 3M byte decoder (model.loader.load_arm) and attach Capture.

    Returns (model, capture). If `model` is already loaded, just attach a new
    capture to it.
    """
    if model is None:
        from loader import load_arm

        model, _ckpt = load_arm(CKPT)
    model.eval()
    return model, Capture(model)


def prompt_ids(text: str) -> list[int]:
    """Prompt ids; the text is normalized exactly as the runtime does."""
    norm = normalize_text(text)
    if norm is None:
        raise ValueError("text normalizes to empty: %r" % (text,))
    raw = norm.encode("utf-8")
    if len(raw) > MAX_TEXT_BYTES:
        raise ValueError("normalized text exceeds the %d-byte window budget" % MAX_TEXT_BYTES)
    return [EOT] + list(raw) + TOOL_PREFIX


def embed_last_hidden(texts, model=None, capture=None) -> np.ndarray:
    """Return (N, 128) float64 last-position pre-norm hidden states."""
    own = False
    if model is None:
        model, capture = load_decoder()
        own = True
    elif capture is None:
        model, capture = load_decoder(model)
        own = True
    out = []
    try:
        for text in texts:
            ids = torch.tensor([prompt_ids(text)], dtype=torch.long)
            with torch.no_grad():
                model(ids)
            h = capture.h[0]  # (T, 128)
            out.append(h[-1].numpy().astype(np.float64))
    finally:
        if own:
            capture.close()
    if not out:
        return np.zeros((0, 128), dtype=np.float64)
    return np.stack(out)


def hashed_ngram_features(texts) -> np.ndarray:
    """Same hashed byte n-gram vector as organ/dense_route.py, L2-normalised.

    Included so the learned head can be compared on the n-gram base; not used
    by the shipped artifact.
    """
    from organ import dense_route as dr

    dim = dr._DIM
    rows = []
    for text in texts:
        v = dr.embed_text(text.lower())
        x = np.zeros(dim, dtype=np.float64)
        for d, w in v.items():
            x[d] = w
        n = np.linalg.norm(x)
        rows.append(x / n if n else x)
    return np.stack(rows) if rows else np.zeros((0, dim), dtype=np.float64)


def load_or_build_split_features(force: bool = False):
    """Load cached (Xtr, Xva) or compute and cache them.

    The cache records the sha256 of both JSONL files and the ordered text hash
    of each split; a mismatch triggers a recompute rather than a silent reuse.
    Returns (Xtr, Xva, train_rows, val_rows, info).
    """
    train = read_rows("train.jsonl")
    val = read_rows("val.jsonl")
    train_texts = [r["text"] for r in train]
    val_texts = [r["text"] for r in val]
    file_hashes = {
        "train_jsonl": sha256_file(os.path.join(DATA, "train.jsonl")),
        "val_jsonl": sha256_file(os.path.join(DATA, "val.jsonl")),
    }
    text_hashes = {
        "train_texts": sha256_texts(train_texts),
        "val_texts": sha256_texts(val_texts),
    }
    info = {
        "train_rows": len(train),
        "val_rows": len(val),
        "file_sha256": file_hashes,
        "text_sha256": text_hashes,
        "normalization": NORMALIZATION_VERSION,
    }
    fresh = False
    if os.path.exists(CACHE) and not force:
        z = np.load(CACHE, allow_pickle=False)
        meta_path = os.path.join(HERE, "features_meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        same = (
            meta.get("text_sha256") == text_hashes
            and meta.get("normalization") == NORMALIZATION_VERSION
            and z["Xtr"].shape == (len(train), 128)
            and z["Xva"].shape == (len(val), 128)
        )
        if same:
            return z["Xtr"], z["Xva"], train, val, {**info, "cache": "hit"}
    t0 = time.time()
    model, cap = load_decoder()
    try:
        Xtr = embed_last_hidden(train_texts, model, cap)
        Xva = embed_last_hidden(val_texts, model, cap)
    finally:
        cap.close()
    dt = time.time() - t0
    info["cache"] = "rebuilt"
    info["embed_wall_s"] = round(dt, 2)
    info["texts_per_s"] = round((len(train_texts) + len(val_texts)) / dt, 1) if dt else 0.0
    np.savez(CACHE, Xtr=Xtr, Xva=Xva)
    json.dump(info, open(os.path.join(HERE, "features_meta.json"), "w"), indent=2)
    return Xtr, Xva, train, val, info



def l2_rows(M: np.ndarray) -> np.ndarray:
    """L2-normalise each row; zero rows stay zero."""
    M = np.asarray(M, dtype=np.float64)
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-9)


def embed_route_features(texts, model=None, capture=None, device=None) -> np.ndarray:
    """Return (N, 256) float64 routed features.

    Per text: h is the pre-norm last-layer residual sequence (T, 128) from the
    model.norm hook. The feature is concat(l2(h[-1]), l2(h.mean(0))) - the
    L2-normalised final-position state and the L2-normalised full-prompt mean
    of the same layer. This is the E1 winner that the shipped artifact uses.

    ``device`` (None/"cpu" or "cuda") moves the frozen decoder and the prompt
    ids for the forward pass; the captured hidden states come back to CPU
    before the NumPy feature math, so the features are the same shape and
    dtype either way. An unavailable device raises torch's own error.
    """
    own = False
    if model is None:
        model, capture = load_decoder()
        own = True
    elif capture is None:
        model, capture = load_decoder(model)
        own = True
    dev = None
    if device is not None and str(device) != "cpu":
        dev = torch.device(device)
        model = model.to(dev)
    lasts, means = [], []
    try:
        for text in texts:
            ids = torch.tensor([prompt_ids(text)], dtype=torch.long)
            if dev is not None:
                ids = ids.to(dev)
            with torch.no_grad():
                model(ids)
            h = capture.h[0].to(torch.float32).cpu().numpy().astype(np.float64)
            lasts.append(h[-1])
            means.append(h.mean(axis=0))
    finally:
        if own:
            capture.close()
    if not lasts:
        return np.zeros((0, 256), dtype=np.float64)
    return np.hstack([l2_rows(np.stack(lasts)), l2_rows(np.stack(means))])


ROUTE_CACHE = os.path.join(HERE, "features_v3.npz")


def load_or_build_route_features(texts, cache_path=None, force=False):
    """Cache concat(l2(last), l2(mean)) features keyed by ordered texts.

    Reuses the on-disk cache only when the ordered text hash matches exactly.
    """
    cache_path = cache_path or ROUTE_CACHE
    key = sha256_texts(list(texts))
    if os.path.exists(cache_path) and not force:
        try:
            z = np.load(cache_path, allow_pickle=False)
            if "cache_key" in z.files and str(z["cache_key"]) == key and z["X"].shape == (len(texts), 256):
                return z["X"].astype(np.float64)
        except Exception:
            pass
    X = embed_route_features(list(texts))
    np.savez(cache_path, cache_key=np.array(key), X=X.astype(np.float32))
    return X

def main():
    Xtr, Xva, train, val, info = load_or_build_split_features(force=True)
    print(json.dumps({
        "Xtr": list(Xtr.shape), "Xva": list(Xva.shape),
        "train_rows": len(train), "val_rows": len(val),
        "embed_wall_s": info.get("embed_wall_s"),
        "texts_per_s": info.get("texts_per_s"),
        "cache": CACHE,
    }, indent=2))


if __name__ == "__main__":
    main()
