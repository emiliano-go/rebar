"""Concept index: passages embedded with e5, searched by nearest neighbour.

The word index finds passages that share words with the question. This channel finds passages
that share a meaning with it (a question about "how heavy" reaching a sentence that says
"displaces 4,200 tonnes"), and it reads Spanish questions against English passages with the
multilingual model.

Ingest only enqueues: one job file per document under ``<root>/jobs`` (the queue is the durable
record). A worker thread embeds the documents in the background and writes one ``.npz`` per
document under ``<root>/vectors`` (chunk texts and their unit vectors), then marks the job in
``<root>/done``. A failure is never silent: it goes to ``<root>/failures/<key>.json``, to stderr,
and the job stays queued. Nothing is embedded on the chat path.

Search is a brute-force dot product over all stored vectors, merged with the word channel by the
caller (organ/grounded/engine.py, reciprocal rank fusion).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

# The two encoders: the English e5 and the multilingual e5 (Rust encoder, no torch on this path).
# Each is named by its folder under models/rust or models_rust_new; an absent folder is an error
# at use, never a silent skip.
_ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "en": lambda: _ROOT / "models" / "rust" / "embedder",           # intfloat/e5-small-v2
    "multi": lambda: Path(os.environ.get("REBAR_ME5_DIR", _ROOT / "models_rust_new" / "me5")),
}
ENABLED = tuple(m for m in os.environ.get("REBAR_CONCEPT_MODELS", "multi").split(",") if m)
PREFIX = {"en": ("passage: ", "query: "), "multi": ("passage: ", "query: ")}
CHUNK = 600           # characters per chunk: a sentence or two, well under the encoder's 256 tokens
_LOCK = threading.Lock()
_WORKERS: dict = {}   # root -> thread
_ENCODERS: dict = {}  # model name -> encoder
_CACHE: dict = {}     # root -> (signature, matrix, texts, names)
_LAST_ERROR: dict = {}


class ConceptError(RuntimeError):
    pass


def _dirs(root: str) -> dict:
    out = {n: os.path.join(root, n) for n in ("jobs", "done", "vectors", "failures")}
    for d in out.values():
        os.makedirs(d, exist_ok=True)
    return out


def chunks(text: str) -> list[str]:
    """Paragraphs, and long paragraphs split at sentence ends into pieces of at most CHUNK characters.

    Every chunk is a verbatim slice of the text (newlines kept), so a table block stays a table and
    a quote taken from a chunk is accepted by quote.accept, the same as one taken from the source.
    """
    out: list[str] = []
    for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]*)*", text):   # blank-line separated paragraphs
        para = m.group()
        if len(para) <= CHUNK:
            out.append(para)
            continue
        # greedy: cut at the last sentence end before the limit
        pos = 0
        while pos < len(para):
            if len(para) - pos <= CHUNK:
                out.append(para[pos:])
                break
            window = para[pos:pos + CHUNK]
            cut = max((x.end() for x in re.finditer(r"[.!?](?=\s)", window)), default=0)
            if cut == 0:
                cut = window.rfind(" ")
                cut = cut if cut > 0 else CHUNK
            out.append(para[pos:pos + cut].strip())
            pos += cut
            while pos < len(para) and para[pos] in " \n":
                pos += 1
    return [c for c in out if c.strip()]


def _encoder(name: str):
    if name not in _ENCODERS:
        from model.rust_encoder import Embedder
        folder = MODELS[name]()
        if not (folder / "model.safetensors").exists():
            raise ConceptError(f"concept model {name!r} missing at {folder}")
        _ENCODERS[name] = Embedder(folder)
    return _ENCODERS[name]


def embed(name: str, texts: list[str], query: bool = False) -> np.ndarray:
    """Unit vectors, one row per text, with the e5 prefix for passages or queries."""
    prefix = PREFIX[name][1 if query else 0]
    return np.asarray(_encoder(name)([prefix + t for t in texts]), dtype=np.float32)


def _key(path: str) -> str:
    st = os.stat(path)
    return hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]


VERSION = "2"        # how a passage is embedded; an index built another way is rebuilt


def _marker(path: str) -> str:
    return VERSION + "\n" + path


def _drop(d: dict, key: str) -> None:
    for path in (os.path.join(d["vectors"], key + ".npz"), os.path.join(d["done"], key),
                 os.path.join(d["jobs"], key + ".json"), os.path.join(d["failures"], key + ".json")):
        if os.path.exists(path):
            os.remove(path)


def _known(d: dict) -> list[tuple[str, str]]:
    """(key, source path) of every document indexed or waiting."""
    out = []
    for f in os.listdir(d["jobs"]):
        if f.endswith(".json"):
            with open(os.path.join(d["jobs"], f)) as fh:
                out.append((f[:-5], json.load(fh)["path"]))
    for key in os.listdir(d["done"]):
        with open(os.path.join(d["done"], key)) as fh:
            version, _, path = fh.read().partition("\n")
        out.append((key, path if version == VERSION else ""))
    return out


def _name_of(d: dict, key: str) -> str:
    """The document a vector file belongs to, also for indexes whose marker does not say."""
    path = os.path.join(d["vectors"], key + ".npz")
    if not os.path.exists(path):
        return ""
    with np.load(path) as z:
        return str(z["name"])


def forget(root: str, name: str | None = None) -> int:
    """Delete the vectors of a document (by file name), or of every document. Returns how many."""
    d = _dirs(root)
    wanted = None if name is None else name.lower()
    keys = {key for key, path in _known(d)
            if wanted is None or os.path.basename(path).lower() == wanted
            or (not path and _name_of(d, key).lower() == wanted)}
    keys |= {f[:-4] for f in os.listdir(d["vectors"]) if f.endswith(".npz")
             and (wanted is None or _name_of(d, f[:-4]).lower() == wanted)}
    for key in keys:
        _drop(d, key)
    _CACHE.pop(root, None)
    return len(keys)


def enqueue(root: str, paths: list[str]) -> dict:
    """Write one job per document not yet embedded. Returns the counts; cheap enough for chat."""
    d = _dirs(root)
    queued = skipped = 0
    for path in paths:
        if not os.path.isfile(path):
            continue
        key = _key(path)
        source_now = os.path.abspath(path)
        for old, source in _known(d):
            # an edited file, or one indexed the old way: its earlier passages go
            stale = old != key and source == source_now
            unknown = not source and _name_of(d, old) == os.path.basename(path)
            if stale or unknown:
                _drop(d, old)
        if os.path.exists(os.path.join(d["done"], key)):
            skipped += 1
            continue
        tmp = os.path.join(d["jobs"], key + ".tmp")
        with open(tmp, "w") as fh:
            json.dump({"path": os.path.abspath(path), "name": os.path.basename(path)}, fh)
        os.replace(tmp, os.path.join(d["jobs"], key + ".json"))
        queued += 1
    start(root)
    return {"queued": queued, "already": skipped}


def _in_context(name: str, pieces: list[str]) -> list[str]:
    """What is embedded for each passage: "Her home port is Vigo" alone does not say whose. The
    file name and the end of the passage before go into the vector; the stored text stays verbatim."""
    title = re.sub(r"[_\-.]+", " ", os.path.splitext(name)[0])
    out = []
    for i, piece in enumerate(pieces):
        before = re.split(r"(?<=[.!?])\s+", pieces[i - 1])[-1][-160:] if i else ""
        out.append(" ".join(x for x in (title + ":", before, piece) if x))
    return out


def _run(root: str) -> None:
    d = _dirs(root)
    while True:
        jobs = sorted(f for f in os.listdir(d["jobs"]) if f.endswith(".json"))
        if not jobs:
            break
        for job in jobs:
            key = job[:-5]
            try:
                with open(os.path.join(d["jobs"], job)) as fh:
                    spec = json.load(fh)
                with open(spec["path"], errors="ignore") as fh:
                    pieces = chunks(fh.read())
                if not pieces:
                    raise ConceptError("no text in " + spec["name"])
                arrays = {"texts": np.array(pieces)}
                seen = _in_context(spec["name"], pieces)
                for name in ENABLED:
                    arrays[name] = np.concatenate([embed(name, seen[i:i + 32])
                                                   for i in range(0, len(pieces), 32)])
                tmp = os.path.join(d["vectors"], key + ".tmp.npz")
                np.savez(tmp, name=np.array(spec["name"]), **arrays)
                os.replace(tmp, os.path.join(d["vectors"], key + ".npz"))
                if not os.path.exists(os.path.join(d["jobs"], job)):
                    _drop(d, key)           # forgotten while it was being embedded
                    continue
                with open(os.path.join(d["done"], key), "w") as fh:
                    fh.write(_marker(spec["path"]))
                os.remove(os.path.join(d["jobs"], job))
                fail = os.path.join(d["failures"], key + ".json")
                if os.path.exists(fail):
                    os.remove(fail)
            except Exception as exc:   # a failure is recorded and printed; the job stays queued
                msg = f"{type(exc).__name__}: {exc}"
                _LAST_ERROR[root] = msg
                sys.stderr.write(f"rebar concept index failed on {job}: {msg}\n")
                with open(os.path.join(d["failures"], key + ".json"), "w") as fh:
                    json.dump({"job": job, "error": msg, "at": time.time()}, fh)
    with _LOCK:
        _WORKERS.pop(root, None)


def start(root: str) -> None:
    with _LOCK:
        t = _WORKERS.get(root)
        if t is None or not t.is_alive():
            t = threading.Thread(target=_run, args=(root,), name="concept-index", daemon=True)
            _WORKERS[root] = t
            t.start()


def status(root: str) -> dict:
    d = _dirs(root)
    pending = len([f for f in os.listdir(d["jobs"]) if f.endswith(".json")])
    done = len(os.listdir(d["done"]))
    failed = len(os.listdir(d["failures"]))
    running = root in _WORKERS and _WORKERS[root].is_alive()
    return {"pending": pending, "done": done, "failed": failed, "running": running,
            "last_error": _LAST_ERROR.get(root)}


def drain(root: str, timeout: float = 3600.0) -> dict:
    """Wait until the queue is empty (the harness and tests use it; the chat path never does)."""
    end = time.time() + timeout
    while time.time() < end:
        s = status(root)
        if s["pending"] == 0 and not s["running"]:
            return s
        time.sleep(0.5)
    return status(root)


def _load(root: str, allowed: set | None):
    d = _dirs(root)
    files = sorted(f for f in os.listdir(d["vectors"]) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    sig = tuple(files)
    cached = _CACHE.get(root)
    if cached is None or cached[0] != sig:
        mats = {n: [] for n in ENABLED}
        texts, names = [], []
        for f in files:
            with np.load(os.path.join(d["vectors"], f)) as z:
                name = str(z["name"])
                for n in ENABLED:
                    mats[n].append(z[n])
                texts += [str(t) for t in z["texts"]]
                names += [name] * len(z["texts"])
        full = {n: np.concatenate(mats[n]) if mats[n] else np.empty((0, 0), np.float32) for n in ENABLED}
        _CACHE[root] = (sig, full, texts, names)
        cached = _CACHE[root]
    return cached[1], cached[2], cached[3]


def search(root: str, query: str, k: int = 8, allowed: set | None = None, models=None) -> list:
    """(chunk text, document name) by cosine, best first, over the models asked for.

    `allowed` limits the answer to documents of the current archive (basenames). Models that are
    not enabled are not searched: the caller sees fewer hits, never a made-up score.
    """
    mats, texts, names = _load(root, allowed)
    if not texts:
        return []
    use = [m for m in (models or ENABLED) if m in mats and mats[m].size]
    if not use:
        return []
    score = np.zeros(len(texts), np.float32)
    for m in use:
        q = embed(m, [query], query=True)[0]
        score += mats[m] @ q / len(use)
    order = np.argsort(-score)
    out = []
    for i in order:
        if allowed is not None and names[i] not in allowed:
            continue
        out.append((texts[i], names[i]))
        if len(out) >= k:
            break
    return out
