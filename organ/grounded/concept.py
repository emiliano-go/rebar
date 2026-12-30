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

import codecs
import hashlib
import io
import json
import os
import sys
import threading
import time
import zipfile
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
_LAST_ERROR: dict = {}


class ConceptError(RuntimeError):
    pass


def _dirs(root: str) -> dict:
    out = {n: os.path.join(root, n) for n in ("jobs", "done", "vectors", "failures")}
    for d in out.values():
        os.makedirs(d, exist_ok=True)
    return out


_SENTENCE_END = set(".!?。！？؟।…")


def _split_paragraph(para: str, final: bool):
    out: list[str] = []
    while len(para) > CHUNK:
        window = para[:CHUNK]
        cut = 0
        for i, ch in enumerate(window):
            if ch in _SENTENCE_END and (i + 1 == len(window) or window[i + 1].isspace()):
                cut = i + 1
        if cut == 0:
            cut = window.rfind(" ")
            if cut <= 0:
                cut = CHUNK
        piece = para[:cut].strip()
        if piece:
            out.append(piece)
        para = para[cut:]
        while para and para[0] in " \n\t":
            para = para[1:]
    if final:
        if para.strip():
            out.append(para.strip())
        para = ""
    return out, para


class _ChunkBuffer:
    """Paragraph-aware streaming chunker; no regex and bounded pending text."""

    def __init__(self):
        self.line = ""
        self.para = ""

    def _flush(self):
        pieces, self.para = _split_paragraph(self.para, True)
        return pieces

    def feed(self, text: str) -> list[str]:
        out: list[str] = []
        self.line += text
        while "\n" in self.line:
            line, self.line = self.line.split("\n", 1)
            if not line.strip():
                out.extend(self._flush())
            else:
                self.para += line + "\n"
                pieces, self.para = _split_paragraph(self.para, False)
                out.extend(pieces)
        if len(self.line) > CHUNK * 2:
            self.para += self.line
            self.line = ""
            pieces, self.para = _split_paragraph(self.para, False)
            out.extend(pieces)
        return out

    def finish(self):
        out: list[str] = []
        if self.line:
            self.para += self.line
            self.line = ""
        out.extend(self._flush())
        return out


def chunks(text: str) -> list[str]:
    """Paragraphs and long paragraphs split at sentence ends, without regexes."""
    buf = _ChunkBuffer()
    out = buf.feed(text)
    out.extend(buf.finish())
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


VERSION = "4"        # normalized text + structure appendix; older indexes rebuild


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
    _INDEX.pop(root, None)
    return len(keys)


def enqueue(root: str, paths: list[str], appendices: dict | None = None) -> dict:
    """Write one job per document not yet embedded. Returns the counts; cheap enough for chat.

    The known-document list is read once per call (it was read once per path: quadratic in the
    number of documents on a large folder). ``contents`` may supply the text to embed
    for a path, so an archive's derived structure sections are indexed alongside the file.
    """
    d = _dirs(root)
    known = _known(d)
    queued = skipped = 0
    for path in paths:
        if not os.path.isfile(path):
            continue
        key = _key(path)
        source_now = os.path.abspath(path)
        for old, source in list(known):
            # an edited file, or one indexed the old way: its earlier passages go
            stale = old != key and source == source_now
            unknown = not source and _name_of(d, old) == os.path.basename(path)
            if stale or unknown:
                _drop(d, old)
                known.remove((old, source))
        if os.path.exists(os.path.join(d["done"], key)):
            skipped += 1
            continue
        spec = {"path": os.path.abspath(path), "name": os.path.basename(path)}
        if appendices and path in appendices:
            spec["appendix"] = str(appendices[path])
        tmp = os.path.join(d["jobs"], key + ".tmp")
        with open(tmp, "w") as fh:
            json.dump(spec, fh)
        os.replace(tmp, os.path.join(d["jobs"], key + ".json"))
        known.append((key, os.path.abspath(path)))
        queued += 1
    start(root)
    return {"queued": queued, "already": skipped}


def _last_sentence(text: str) -> str:
    cut = -1
    for i, ch in enumerate(text):
        if ch in _SENTENCE_END and i + 1 < len(text) and text[i + 1].isspace():
            cut = i + 1
    fragment = text[cut:] if cut >= 0 else text
    return fragment[-160:]


def _in_context(name: str, pieces: list[str], previous: str = "") -> list[str]:
    """What is embedded for each passage: "Her home port is Vigo" alone does not say whose. The
    file name and the end of the passage before go into the vector; the stored text stays verbatim."""
    title = os.path.splitext(name)[0]
    for ch in "_-.":
        title = title.replace(ch, " ")
    out = []
    for i, piece in enumerate(pieces):
        prev = pieces[i - 1] if i else previous
        before = _last_sentence(prev) if prev else ""
        out.append(" ".join(x for x in (title + ":", before, piece) if x))
    return out


def _iter_source_chunks(path: str, appendix: str | None = None):
    """Stream every chunk of the source file, then any structure appendix."""
    from organ.consumer.ingest import normalize_text
    decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")
    buf = _ChunkBuffer()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1 << 20)
            if not block:
                break
            text = normalize_text(decoder.decode(block))
            for piece in buf.feed(text):
                if piece.strip():
                    yield piece
    tail = normalize_text(decoder.decode(b"", final=True))
    if tail:
        for piece in buf.feed(tail):
            if piece.strip():
                yield piece
    if appendix:
        for piece in buf.feed("\n\n" + normalize_text(appendix)):
            if piece.strip():
                yield piece
    for piece in buf.finish():
        if piece.strip():
            yield piece


def _npy_bytes(arr) -> bytes:
    bio = io.BytesIO()
    np.save(bio, arr, allow_pickle=False)
    return bio.getvalue()


def _run(root: str) -> None:
    """Every queued job once. One that failed stays queued for the next `start`; it is not tried
    again at once, which would keep a processor busy for as long as the server runs."""
    d = _dirs(root)
    tried: set[str] = set()
    while os.path.isdir(d["jobs"]):
        with _LOCK:     # with `start`: a job queued now is seen here or starts a worker of its own
            jobs = sorted(f for f in os.listdir(d["jobs"]) if f.endswith(".json") and f not in tried)
            if not jobs:
                _WORKERS.pop(root, None)
                return
        for job in jobs:
            tried.add(job)
            key = job[:-5]
            try:
                with open(os.path.join(d["jobs"], job)) as fh:
                    spec = json.load(fh)
                tmp = os.path.join(d["vectors"], key + ".tmp.npz")
                batch = []
                previous = ""
                batch_sizes = []
                batch_no = 0
                with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
                    def flush_batch():
                        nonlocal batch, previous, batch_no
                        if not batch:
                            return
                        seen = _in_context(spec["name"], batch, previous)
                        zf.writestr("texts_%05d.npy" % batch_no,
                                    _npy_bytes(np.array(batch)))
                        for name in ENABLED:
                            vectors = np.concatenate(
                                [embed(name, seen[i:i + 32])
                                 for i in range(0, len(seen), 32)])
                            zf.writestr("%s_%05d.npy" % (name, batch_no),
                                        _npy_bytes(vectors))
                        batch_sizes.append(len(batch))
                        previous = batch[-1]
                        batch = []
                        batch_no += 1
                    for piece in _iter_source_chunks(spec["path"], spec.get("appendix")):
                        batch.append(piece)
                        if len(batch) >= 32:
                            flush_batch()
                    flush_batch()
                    zf.writestr("name.npy", _npy_bytes(np.array(spec["name"])))
                    zf.writestr("batch_sizes.npy",
                                _npy_bytes(np.array(batch_sizes, np.int64)))
                if batch_no:
                    os.replace(tmp, os.path.join(d["vectors"], key + ".npz"))
                else:                       # read to its end and no text in it: done, with nothing to find
                    os.remove(tmp)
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
                if not os.path.isdir(d["jobs"]):
                    break                   # the workspace is gone, and its queue with it
                msg = f"{type(exc).__name__}: {exc}"
                _LAST_ERROR[root] = msg
                sys.stderr.write(f"rebar concept index failed on {job}: {msg}\n")
                with open(os.path.join(d["failures"], key + ".json"), "w") as fh:
                    json.dump({"job": job, "error": msg, "at": time.time()}, fh)
    sys.stderr.write(f"rebar concept index: {root} is gone, its worker ends\n")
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
        if not s["running"]:        # what failed stays queued: `pending` says how many
            return s
        time.sleep(0.5)
    return status(root)


# ---- store: float32 vectors, incremental per-file buffer, texts read on demand -------------
# Replaces _load / search from the big-loop version. Same on-disk npz per document (the queue's
# durable record is unchanged); the in-memory index is one float32 matrix that grows by appending
# the new documents' rows, with a row -> (file, row) map. Texts are read from the npz only for the
# rows that make the answer. Search scores blocks of rows in float32 and takes the top k with
# argpartition, so memory is O(rows * dim * 2 bytes), not a float32 copy of every document.

BLOCK = 16384          # rows scored per block (float32 transient: BLOCK * dim * 4 bytes)


class _Index:
    def __init__(self):
        self.sig = None          # tuple of loaded file names, in order
        self.files = []          # file names
        self.names = []          # document name per file
        self.file_rows = []      # rows per file
        self.mats = {}           # model -> float32 matrix, capacity-doubled
        self.n = 0               # used rows
        self.row_file = None     # int32 row -> file index
        self.row_local = None    # int32 row -> row within its file
        self.texts_cache = {}    # file -> texts array (small LRU)


_INDEX: dict = {}   # root -> _Index


def _grow(buf, need: int, dim: int, used: int):
    if buf is not None and buf.shape[0] >= need:
        return buf
    cap = max(need, int(buf.shape[0] * 1.5) + 1024 if buf is not None else need + 1024)
    out = np.empty((cap, dim), np.float32)
    if buf is not None and used:
        out[:used] = buf[:used]
    return out


def _load(root: str, allowed: set | None):
    d = _dirs(root)
    files = sorted(f for f in os.listdir(d["vectors"]) if f.endswith(".npz") and not f.endswith(".tmp.npz"))
    idx = _INDEX.get(root)
    if idx is None:
        idx = _INDEX[root] = _Index()
    if idx.sig == tuple(files):
        return idx
    kept = set(files)
    if idx.sig is None or any(f not in kept for f in idx.files):
        # a document was removed or replaced: rebuild from the files (rare)
        idx = _INDEX[root] = _Index()
    have = set(idx.files)
    for f in files:
        if f in have:
            continue
        with np.load(os.path.join(d["vectors"], f)) as z:
            name = str(z["name"])
            if "texts" in z.files:
                rows = int(z[ENABLED[0]].shape[0]) if ENABLED else int(z["texts"].shape[0])
            else:
                ids = _batch_ids(z)
                if "batch_sizes" in z.files:
                    rows = int(np.sum(z["batch_sizes"]))
                else:
                    rows = int(sum(z["texts_" + b].shape[0] for b in ids))
            if not ENABLED or rows == 0:
                continue
            fi = len(idx.files)
            idx.files.append(f)
            idx.names.append(name)
            idx.file_rows.append(rows)
            for m in ENABLED:
                if "texts" in z.files:
                    arr = np.asarray(z[m], dtype=np.float32)
                else:
                    ids = _batch_ids(z)
                    arr = np.concatenate([
                        np.asarray(z["%s_%s" % (m, b)], dtype=np.float32)
                        for b in ids], axis=0) if ids else np.empty((0, 0), np.float32)
                idx.mats[m] = _grow(idx.mats.get(m), idx.n + rows, arr.shape[1], idx.n)
                idx.mats[m][idx.n: idx.n + rows] = arr
            rf = np.full(rows, fi, np.int32)
            rl = np.arange(rows, dtype=np.int32)
            idx.row_file = rf if idx.row_file is None else np.concatenate([idx.row_file, rf])
            idx.row_local = rl if idx.row_local is None else np.concatenate([idx.row_local, rl])
            idx.n += rows
    idx.sig = tuple(files)
    return idx


def _batch_ids(z) -> list[str]:
    ids = set()
    for key in z.files:
        if key.startswith("texts_"):
            ids.add(key.rpartition("_")[2])
    return sorted(ids)


def _text_at(root: str, idx: _Index, fi: int, local: int) -> str:
    f = idx.files[fi]
    with np.load(os.path.join(_dirs(root)["vectors"], f)) as z:
        if "texts" in z.files:
            return str(z["texts"][local])
        ids = _batch_ids(z)
        sizes = z["batch_sizes"] if "batch_sizes" in z.files else None
        offset = 0
        for i, b in enumerate(ids):
            size = int(sizes[i]) if sizes is not None else int(z["texts_" + b].shape[0])
            if local < offset + size:
                return str(z["texts_" + b][local - offset])
            offset += size
    return ""


def search(root: str, query: str, k: int = 8, allowed: set | None = None, models=None) -> list:
    """(chunk text, document name) by cosine, best first, over the models asked for.

    `allowed` limits the answer to documents of the current archive (basenames). Models that are
    not enabled are not searched: the caller sees fewer hits, never a made-up score.
    """
    idx = _load(root, allowed)
    if idx.n == 0:
        return []
    use = [m for m in (models or ENABLED) if m in idx.mats]
    if not use:
        return []
    score = np.zeros(idx.n, np.float32)
    for m in use:
        q = embed(m, [query], query=True)[0].astype(np.float32)
        mat = idx.mats[m]
        for s in range(0, idx.n, BLOCK):
            e = min(idx.n, s + BLOCK)
            score[s:e] += mat[s:e].astype(np.float32, copy=False) @ q / len(use)
    if allowed is not None:
        ok = np.array([n in allowed for n in idx.names], dtype=bool)
        score = np.where(ok[idx.row_file], score, -np.inf)
    take = min(k * 4 + 16, idx.n)
    cand = np.argpartition(-score, take - 1)[:take]
    cand = cand[np.argsort(-score[cand], kind="stable")]
    out = []
    seen = set()
    for r in cand:
        if not np.isfinite(score[r]):
            continue
        fi, local = int(idx.row_file[r]), int(idx.row_local[r])
        text = _text_at(root, idx, fi, local)
        if text in seen:
            continue
        seen.add(text)
        out.append((text, idx.names[fi]))
        if len(out) >= k:
            break
    return out
