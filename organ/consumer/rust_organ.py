"""Adapter from the Rust rebar-organ to the consumer's span shape.

ranked_spans() in consumer_text returns [(text, filename)]. This adapter
either spawns the Rust binary per call (fallback) or, preferably, keeps
a long-lived `serve` daemon holding the archive open (one JSON object
per line in each direction) so per-query cost is search-only, not
spawn + sidecar load. The archive is built/maintained with the
rebar-organ CLI/daemon; this module never builds the in-memory monolith.

Wiring: ingest_files attaches a RustOrgan to ctx["rust"] when
REBAR_ORGAN_RS=1 (or REBAR_ORGAN_RS_ARCHIVE is set) and every input is a
plain-text file; ranked_spans then serves retrieval from Rust. There is
no Python index to fall back to: a Rust failure is an abstention. attach
also populates ctx["_stemvocab"] from the Rust py_stems op, so
stemvocab() never rescans the in-memory doc.
Binary: env REBAR_ORGAN_RS_BIN, else <repo>/organ-rs/target/release/rebar-organ.
Archive: env REBAR_ORGAN_RS_ARCHIVE, else ~/.local/share/rebar/organ.
Re-ingesting identical content is a no-op in the Rust store (fingerprint
dedup), so repeated ingest_files calls do not pile up versions.
"""
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
from bisect import bisect_right
from collections import OrderedDict

try:
    from .span_hit import SpanHit
except ImportError:                      # flat import path
    from span_hit import SpanHit

_TEXT_EXTS = {".md", ".markdown", ".txt", ".text", ".rst", ".py", ".rs",
              ".json", ".log", ".org"}

# Stem vocabulary cache: archive path -> (epoch, generation, stem set). The
# daemon sends only the stems added since `generation`; a new RustOrgan for the
# same archive in this process reuses it instead of re-fetching the full list.
_STEM_CACHE = {}
_STEM_CACHE_LOCK = threading.Lock()


class OrganError(RuntimeError):
    """The organ ran and failed (a panic or a refused request).

    Distinct from "the organ is not there": callers that can fall back to
    another retrieval path may do so for an unavailable organ, but a failed
    organ must become a named abstention, never an unrelated answer.
    """


def _env_int(name, default):
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


# Bounded caches: a slice only pays for the chunks it spans, and a long-lived
# daemon session cannot grow without limit while it serves many documents.
#
# The harness resolves the numbers (core_py.harness_caps) and pushes them in
# with configure_caches(): this layer is below core_py and may not import it
# (the layering gate), so the budget crosses as data. An explicit environment
# variable still wins over the pushed value, and the constructors read at call
# time so a configured budget applies without re-importing the module.
_CACHE_SETTINGS = {}
_CACHE_ROWS = {
    # local name: (environment, harness cap, default)
    "chunk_entries": ("REBAR_ORGAN_CHUNK_CACHE_ENTRIES",
                      "organ_chunk_cache_entries", 64),
    "chunk_bytes": ("REBAR_ORGAN_CHUNK_CACHE_BYTES",
                    "organ_chunk_cache_bytes", 8 << 20),
    "doc_bytes": ("REBAR_ORGAN_DOC_CACHE_BYTES",
                  "organ_doc_cache_bytes", 8 << 20),
    "fetch_entries": ("REBAR_ORGAN_FETCH_CACHE_ENTRIES",
                      "organ_fetch_cache_entries", 128),
    "fetch_bytes": ("REBAR_ORGAN_FETCH_CACHE_BYTES",
                    "organ_fetch_cache_bytes", 8 << 20),
    "search_entries": ("REBAR_ORGAN_SEARCH_CACHE_ENTRIES",
                       "organ_search_cache_entries", 16),
    "context_entries": ("REBAR_ORGAN_CONTEXT_CACHE_ENTRIES",
                        "organ_context_cache_entries", 16),
    "join_entries": ("REBAR_ORGAN_JOIN_CACHE_ENTRIES",
                     "organ_join_cache_entries", 64),
}


def _cache_value(key):
    env_name, cap_name, default = _CACHE_ROWS[key]
    raw = os.environ.get(env_name)
    if raw not in (None, ""):
        return _env_int(env_name, default)
    return int(_CACHE_SETTINGS.get(cap_name, default))


def configure_caches(budgets=None, entries=None):
    """Apply harness-resolved cache numbers; return the effective config.

    ``budgets`` and ``entries`` are keyed by harness cap name
    (``organ_fetch_cache_bytes``, ...). Called by the deployment surface that
    is allowed to read the settings, before controllers are built. Nothing is
    allocated here: the next RustOrgan reads the numbers.
    """
    _CACHE_SETTINGS.update(budgets or {})
    _CACHE_SETTINGS.update(entries or {})
    return cache_configuration()


def cache_configuration():
    """The numbers the next cache construction will use."""
    return {key: _cache_value(key) for key in _CACHE_ROWS}


class _LRU:
    """Small thread-safe LRU with an optional byte budget."""

    def __init__(self, max_entries, max_bytes=None):
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = None if max_bytes is None else max(0, int(max_bytes))
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def _size(value):
        try:
            return len(value)
        except TypeError:
            return 0

    def get(self, key):
        with self._lock:
            try:
                value = self._items.pop(key)
            except KeyError:
                return None
            self._items[key] = value
            return value

    def put(self, key, value):
        size = self._size(value)
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= self._size(old)
            if self._max_bytes is not None and size > self._max_bytes:
                return
            while self._items and (
                    len(self._items) >= self._max_entries
                    or (self._max_bytes is not None
                        and self._bytes + size > self._max_bytes)):
                _, evicted = self._items.popitem(last=False)
                self._bytes -= self._size(evicted)
            self._items[key] = value
            self._bytes += size

    def clear(self):
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def __len__(self):
        with self._lock:
            return len(self._items)

    @property
    def nbytes(self):
        with self._lock:
            return self._bytes


def _repo_root():
    # organ/consumer/rust_organ.py -> repo root is two levels up
    return os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def find_binary():
    env = os.environ.get("REBAR_ORGAN_RS_BIN")
    if env:
        return env if os.path.exists(env) else None
    cand = os.path.join(_repo_root(), "organ-rs", "target", "release", "rebar-organ")
    return cand if os.path.exists(cand) else None


def default_archive():
    env = os.environ.get("REBAR_ORGAN_RS_ARCHIVE")
    if env:
        return env
    data_root = os.environ.get("REBAR_DATA_ROOT", "").strip()
    if data_root:
        # A suite or deployment that redirects the workspace root must not
        # fall back to the developer's shared archive in ~/.local/share.
        return os.path.join(data_root, "organ")
    return os.path.expanduser("~/.local/share/rebar/organ")


def slugify(s):
    """Mirror of the Rust slugify (doc ids from file stems)."""
    out = []
    for c in s.lower():
        if c.isalnum() or c in "-_":
            out.append(c)
        elif not out or out[-1] != "-":
            out.append("-")
    slug = "".join(out).strip("-")
    return slug[:64] or "doc"


def enabled():
    return (os.environ.get("REBAR_ORGAN_RS", "").lower() in ("1", "true", "yes")
            or bool(os.environ.get("REBAR_ORGAN_RS_ARCHIVE")))


class VirtualDoc:
    """Bytes-like view over Rust archive sections.

    Chunk i is a synthetic ``### filename (kind)`` header followed by
    the fetched section bytes -- the same layout the old in-memory
    corpus had, so span offsets stay meaningful. Slicing fetches only
    overlapping chunks from the daemon; decode() materializes the
    whole corpus (legacy paths only).

    Chunk end offsets are kept in a sorted list so a slice costs
    O(log n + span) instead of walking every chunk. Chunk bytes live in a
    bounded LRU and a full materialization is memoized only while it fits
    the document budget, so a big archive still streams.

    Like bytes, a VirtualDoc is not itself locked: callers share one
    through the docs archive, and ToolCtl serializes turns in-process
    (``self._lock`` in ``_turn_scope``), so the cache needs no lock of
    its own. The RustOrgan caches it fetches through are locked."""

    #: Section ranges per batched fetch when materializing the whole document.
    _FETCH_BATCH = 4096

    def __init__(self, organ, chunks, cache_entries=None, cache_bytes=None,
                 doc_cache_bytes=None):
        # chunks: [(vstart, vend, header_bytes, doc_id, version, start, end)]
        self._organ = organ
        self._chunks = chunks
        # Chunks are built sorted and non-overlapping (ingest.py walks
        # sections in order), so the end offsets are sorted: bisect
        # locates the span without touching the chunk list at all.
        self._ends = [c[1] for c in chunks]
        self._len = chunks[-1][1] if chunks else 0
        self._cache_entries = (max(1, _cache_value("chunk_entries"))
                               if cache_entries is None
                               else max(1, int(cache_entries)))
        self._cache_max_bytes = (max(1, _cache_value("chunk_bytes"))
                                 if cache_bytes is None
                                 else max(1, int(cache_bytes)))
        self._doc_cache_bytes = (max(0, _cache_value("doc_bytes"))
                                 if doc_cache_bytes is None
                                 else max(0, int(doc_cache_bytes)))
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._mat = None
        self._fetches = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def __len__(self):
        return self._len

    def cache_info(self):
        return {"entries": len(self._cache), "bytes": self._cache_bytes,
                "max_entries": self._cache_entries,
                "max_bytes": self._cache_max_bytes,
                "hits": self._cache_hits, "misses": self._cache_misses,
                "fetches": self._fetches,
                "document_memoized": self._mat is not None}

    def _first_overlap(self, pos):
        """Index of the first chunk whose end is past ``pos`` (O(log n))."""
        # ends are sorted, so this is exact for contiguous chunks and safe
        # across gaps: empty chunks are skipped because end == start <= pos
        return bisect_right(self._ends, pos)

    def _cache_store(self, idx, data):
        old = self._cache.pop(idx, None)
        if old is not None:
            self._cache_bytes -= len(old)
        if len(data) > self._cache_max_bytes:
            return
        while self._cache and (
                len(self._cache) >= self._cache_entries
                or self._cache_bytes + len(data) > self._cache_max_bytes):
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted)
        self._cache[idx] = data
        self._cache_bytes += len(data)

    def _chunk_bytes(self, idx):
        data = self._cache.get(idx)
        if data is not None:
            self._cache.move_to_end(idx)
            self._cache_hits += 1
            return data
        self._cache_misses += 1
        _vs, _ve, header, doc_id, ver, start, end = self._chunks[idx]
        data = header + self._organ.fetch_bytes(doc_id, ver, start, end)
        self._fetches += 1
        self._cache_store(idx, data)
        return data

    def _materialize(self):
        if self._mat is not None:
            return self._mat
        fetch_many = getattr(self._organ, "fetch_many", None)
        if fetch_many is None:
            data = b"".join(self._chunk_bytes(i)
                            for i in range(len(self._chunks)))
        else:
            # One daemon round trip per batch instead of one per section:
            # a full decode of a 3,824-document archive is ~12k ranges.
            parts = []
            for base in range(0, len(self._chunks), self._FETCH_BATCH):
                idxs = range(base, min(base + self._FETCH_BATCH, len(self._chunks)))
                slots = [None] * len(idxs)
                refs, todo = [], []
                for j, i in enumerate(idxs):
                    data = self._cache.get(i)
                    if data is not None:
                        self._cache.move_to_end(i)
                        self._cache_hits += 1
                        slots[j] = data
                        continue
                    _vs, _ve, header, doc_id, ver, start, end = self._chunks[i]
                    refs.append((doc_id, ver, start, end))
                    todo.append((j, i, header))
                blobs = fetch_many(refs) if refs else []
                if blobs is None:
                    for j, i, _h in todo:
                        slots[j] = self._chunk_bytes(i)
                else:
                    for (j, _i, header), body in zip(todo, blobs):
                        self._cache_misses += 1
                        self._fetches += 1
                        slots[j] = header + body
                parts.extend(slots)
            data = b"".join(parts)
        if self._doc_cache_bytes and len(data) <= self._doc_cache_bytes:
            self._mat = data
        return data

    # bytes-compatible conveniences for legacy consumers/tests
    __hash__ = object.__hash__

    def __eq__(self, other):
        if isinstance(other, VirtualDoc):
            return self._materialize() == other._materialize()
        if isinstance(other, (bytes, bytearray)):
            return self._materialize() == bytes(other)
        return NotImplemented

    def find(self, sub, start=0, end=None):
        data = self._materialize()
        return data.find(sub, start) if end is None else data.find(sub, start, end)

    def index(self, sub, start=0, end=None):
        data = self._materialize()
        return data.index(sub, start) if end is None else data.index(sub, start, end)

    def count(self, sub, start=0, end=None):
        data = self._materialize()
        return data.count(sub, start) if end is None else data.count(sub, start, end)

    def __contains__(self, key):
        return self.find(key) >= 0

    def __bytes__(self):
        return self._materialize()

    def decode(self, encoding="latin-1", errors="strict"):
        return self._materialize().decode(encoding, errors)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self._len)
            if step != 1:
                return self._materialize()[key]
            if start >= stop:
                return b""
            parts = []
            idx = self._first_overlap(start)
            n = len(self._chunks)
            while idx < n:
                vs, ve, _h, _d, _v, _s, _e = self._chunks[idx]
                if vs >= stop:
                    break
                data = self._chunk_bytes(idx)
                lo = max(start, vs) - vs
                hi = min(stop, ve) - vs
                if hi > lo:
                    parts.append(data[lo:hi])
                idx += 1
            if len(parts) == 1:
                return parts[0]  # single chunk: the span copy is the answer
            return b"".join(parts)
        if isinstance(key, int):
            idx = key % self._len if self._len else key
            if idx < 0 or idx >= self._len:
                raise IndexError("VirtualDoc index out of range")
            ci = self._first_overlap(idx)
            if ci < len(self._chunks):
                vs, ve, _h, _d, _v, _s, _e = self._chunks[ci]
                if vs <= idx < ve:
                    return self._chunk_bytes(ci)[idx - vs]
            raise IndexError("VirtualDoc index out of range")
        raise TypeError("VirtualDoc indices must be int or slice")


class RustOrgan:
    def __init__(self, binary, archive):
        self.binary = binary
        self.archive = archive
        self._proc = None
        self._lock = threading.Lock()
        self._daemon_failed = False
        # Ops the running binary advertised in its ping reply. None means
        # "not asked yet"; an empty set means the binary is older than the
        # capability field and callers must stay on the ops it always had.
        self._caps = None
        # The archive is immutable per (doc, version, byte range), so these
        # caches stay valid across daemon restarts; close() releases them.
        self._fetch_cache = _LRU(_cache_value("fetch_entries"),
                                 _cache_value("fetch_bytes"))
        self._search_cache = _LRU(_cache_value("search_entries"))
        self._context_cache = _LRU(_cache_value("context_entries"))
        self._join_cache = _LRU(_cache_value("join_entries"))

    @classmethod
    def from_env(cls):
        b = find_binary()
        if not b:
            return None
        return cls(b, default_archive())

    # -- daemon plumbing -------------------------------------------------
    def _daemon(self):
        if self._proc is not None:
            return self._proc
        if self._daemon_failed:
            return None
        try:
            self.ensure()
            p = subprocess.Popen([self.binary, "serve", self.archive],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 text=True, bufsize=1)
            p.stdin.write(json.dumps({"op": "ping"}) + "\n")
            p.stdin.flush()
            hello = p.stdout.readline()
            if "ok" not in hello:
                raise RuntimeError("daemon ping failed")
            try:
                self._caps = frozenset(json.loads(hello).get("ops") or ())
            except Exception:
                self._caps = frozenset()
            self._proc = p
            return p
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
            self._daemon_failed = True
            return None

    def _call(self, obj, raise_errors=False):
        """Daemon request -> parsed response, or None to use CLI fallback.

        With ``raise_errors`` an explicit ``{"error": ...}`` reply raises
        :class:`OrganError` instead of being treated as an absent daemon, so
        the caller can tell "the organ failed" from "the organ is not here".
        """
        with self._lock:
            p = self._daemon()
            if p is None:
                return None
            try:
                p.stdin.write(json.dumps(obj) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError("daemon closed")
                resp = json.loads(line)
                if isinstance(resp, dict) and "error" in resp:
                    if raise_errors:
                        raise OrganError(str(resp["error"]))
                    raise RuntimeError(resp["error"])
                return resp
            except OrganError:
                raise
            except Exception:
                self._daemon_failed = True
                try:
                    p.kill()
                except Exception:
                    pass
                self._proc = None
                return None

    # -- operations --------------------------------------------------------
    def _invalidate_queries(self):
        # search/join verdicts depend on archive contents; pending ingests
        # make cached ones stale (fetch stays valid: it is versioned)
        self._search_cache.clear()
        self._context_cache.clear()
        self._join_cache.clear()

    def ensure(self):
        if not os.path.exists(os.path.join(self.archive, "manifest.tsv")):
            subprocess.run([self.binary, "init", self.archive],
                           check=True, capture_output=True, text=True)

    def search_hits(self, query, k=10, doc_ids=None):
        key = (query, k, tuple(doc_ids or ()))
        cached = self._search_cache.get(key)
        if cached is not None:
            return [dict(h) for h in cached]
        obj = {"op": "search", "query": query, "k": k}
        if doc_ids:
            obj["scope"] = {"doc_ids": list(doc_ids)}
        resp = self._call(obj)
        if resp is None:
            cmd = [self.binary, "search", self.archive, query, "--k", str(k), "--json"]
            for d in (doc_ids or []):
                cmd += ["--doc", d]
            r = subprocess.run(cmd, check=True, capture_output=True, text=True)
            resp = json.loads(r.stdout)
        hits = list(resp)
        if all(isinstance(h, dict) for h in hits):
            self._search_cache.put(key, tuple(dict(h) for h in hits))
        return hits

    def search_batch(self, queries, k=10, doc_ids=None):
        """Many queries in one round trip: one hit list per query, in order.

        ``queries`` items are strings or ``{"query", "k", "doc_ids"}`` dicts;
        a dict's own k/doc_ids win over the arguments, so both call shapes
        share one method.  The daemon resolves the archive's vocabulary and
        walks each shard's postings once for the whole batch, while every
        query keeps its own text, k and scope - so the lists are exactly what
        per-query searches would return.  When the running binary predates
        the op (or no daemon runs) this falls back to per-query searches; an
        empty query list is an empty result, never a daemon call.
        """
        reqs = []
        for item in queries:
            if isinstance(item, dict):
                q = item.get("query")
                ik = item.get("k", k)
                ids = item.get("doc_ids")
            else:
                q, ik, ids = item, k, doc_ids
            obj = {"query": q, "k": int(ik)}
            if ids:
                obj["scope"] = {"doc_ids": list(ids)}
            reqs.append(obj)
        if not reqs:
            return []
        key = ("batch", tuple((r["query"], r["k"],
                               tuple((r.get("scope") or {}).get("doc_ids") or ()))
                              for r in reqs))
        cached = self._search_cache.get(key)
        if cached is not None:
            return [list(hits) for hits in cached]
        resp = None
        if self._daemon() is not None and "search_batch" in (self._caps or ()):
            resp = self._call({"op": "search_batch", "k": int(k),
                               "queries": reqs})
        if isinstance(resp, dict):
            resp = resp.get("results")
        if not (isinstance(resp, list) and len(resp) == len(reqs)):
            return [self.search_hits(r["query"], k=r["k"],
                                     doc_ids=(r.get("scope") or {}).get("doc_ids"))
                    for r in reqs]
        self._search_cache.put(
            key, tuple(tuple(dict(h) for h in hits) for hits in resp))
        return resp

    def ranked_hits(self, query, k=10, doc_ids=None):
        """Full organ hits: doc_id/version/start/end/section/score/text."""
        return self.search_hits(query, k=k, doc_ids=doc_ids)

    def ranked_spans(self, query, k=10, doc_ids=None):
        """[(text, doc_id)] — same shape as consumer_text.ranked_spans,
        except the second element is the archive doc_id (the Rust slug),
        not a filesystem path. Each pair is a SpanHit carrying the full
        organ hit on .hit, so citation/evidence code keeps the exact span
        coordinates without a second search."""
        return [SpanHit(h["text"], h["doc_id"], h)
                for h in self.ranked_hits(query, k=k, doc_ids=doc_ids)]

    def rounds_info(self):
        """Descriptive metadata of the round sidecar, or None if unavailable.

        The layer is derived: a missing sidecar is rebuilt from the archive
        documents on first use, so an archive without one still answers.
        """
        resp = self._call({"op": "rounds", "action": "info"})
        if resp is None:
            try:
                r = subprocess.run([self.binary, "rounds-info", self.archive],
                                   check=True, capture_output=True, text=True)
                resp = json.loads(r.stdout)
            except Exception:
                return None
        return resp

    def rounds_search(self, query, k=10, doc_ids=None, neighbors=1,
                      budget=16384, expand=True, time=True):
        """Round-granularity hits with provenance and turn refs, or None.

        Each hit carries the round's doc/version/round number, turn_start/
        turn_end, date range, byte span, score, channels, a `neighbor` flag
        and the member turn refs. Neighbour rounds are admitted under
        `budget` bytes; `dropped_by_budget` counts the ones refused.
        """
        obj = {"op": "rounds", "query": query, "k": int(k),
               "neighbors": int(neighbors), "budget": int(budget),
               "expand": bool(expand), "time": bool(time)}
        if doc_ids:
            obj["scope"] = {"doc_ids": list(doc_ids)}
        resp = self._call(obj)
        if resp is None:
            cmd = [self.binary, "rounds-search", self.archive, query,
                   "--k", str(int(k)), "--neighbors", str(int(neighbors)),
                   "--budget", str(int(budget)), "--json"]
            if not expand:
                cmd.append("--no-expand")
            if not time:
                cmd.append("--no-time")
            for d in (doc_ids or []):
                cmd += ["--doc", d]
            try:
                r = subprocess.run(cmd, check=True, capture_output=True, text=True)
                resp = json.loads(r.stdout)
            except Exception:
                return None
        return resp

    def context_package(self, query=None, k=20, doc_ids=None, budget=32768,
                        intent="answer", refs=None, include_versions=False):
        """Typed context package from the Rust organ, or None if unavailable.

        The package is assembled in Rust (exact section bytes, identity dedup,
        byte budget, version-conflict detection, ref re-verification) and is
        the same JSON the `context` CLI prints. `refs` assembles from spans a
        caller already holds (dicts with doc_id/version/start/end/section/
        score); otherwise `query` searches first under the optional doc scope.

        Returns None when the binary predates the op, the daemon is gone and
        the CLI fallback fails, or the request errors: callers keep their
        existing Python/search path. A returned package may have no evidence
        (`verification.abstained`): that is an answer, not an unavailable op.
        """
        if refs is None and query is None:
            return None
        if refs is not None:
            key = ("refs", tuple((r.get("doc_id"), int(r.get("version", 1)),
                                 int(r.get("start", 0)), int(r.get("end", 0)),
                                 r.get("section", "")) for r in refs),
                   int(budget), intent)
        else:
            key = ("q", query, int(k), tuple(doc_ids or ()), int(budget), intent,
                   bool(include_versions))
        cached = self._context_cache.get(key)
        if cached is not None:
            return cached
        p = self._daemon()
        if p is None or "context" not in (self._caps or ()):
            return None
        obj = {"op": "context", "intent": intent, "budget": int(budget)}
        if include_versions:
            obj["include_versions"] = True
        if refs is not None:
            obj["refs"] = [{"doc_id": r.get("doc_id"),
                            "version": int(r.get("version", 1)),
                            "start": int(r.get("start", 0)),
                            "end": int(r.get("end", 0)),
                            "section": r.get("section", ""),
                            "score": float(r.get("score", 0.0))} for r in refs]
        else:
            obj["query"] = query
            obj["k"] = int(k)
            if doc_ids:
                obj["scope"] = {"doc_ids": list(doc_ids)}
        resp = self._call(obj)
        if resp is None:
            # daemon died mid-request: the CLI answers the same question.
            # Explicit refs have no CLI form (the CLI searches by query), so
            # that path reports unavailable instead of a wrong empty package.
            if refs is not None:
                return None
            cmd = [self.binary, "context", self.archive, intent, query]
            cmd += ["--k", str(int(k)), "--budget", str(int(budget))]
            for d in (doc_ids or []):
                cmd += ["--doc", d]
            try:
                r = subprocess.run(cmd, check=True, capture_output=True, text=True)
                resp = json.loads(r.stdout)
            except Exception:
                return None
        if not isinstance(resp, dict) or "evidence" not in resp:
            return None
        self._context_cache.put(key, resp)
        return resp

    # -- batched search / session-complete assembly ----------------------
    def _supports(self, op):
        """Whether the running daemon advertised an optional operation.

        None means no daemon is available. An empty capability set is an
        older binary: callers must stay on the operations it always had.
        """
        if self._daemon() is None:
            return False
        return self._caps is not None and op in self._caps


    def sessions_for(self, doc_ids):
        """Every section row of the named documents (session-complete).

        A multi-hop question needs whole sessions, not the top-k windows that
        happened to match. Returns None when the binary has no ``sessions``
        op, so a caller can tell "unsupported" from "no sections".
        """
        ids = list(dict.fromkeys(doc_ids or ()))
        if not ids:
            return []
        if not self._supports("sessions"):
            return None
        resp = self._call({"op": "sessions", "doc_ids": ids})
        if resp is None:
            return None
        wanted = set(ids)
        return [s for s in resp.get("sections") or [] if s.get("doc_id") in wanted]

    # -- bi-temporal validity claim log -----------------------------------
    @staticmethod
    def _owner(owner):
        return owner if owner is not None else os.environ.get("REBAR_OWNER", "")

    def claim_ingest(self, claims, owner=None):
        """Assert claims into the archive's append-only validity log.

        ``claims`` rows carry subject/relation/value and optional
        valid_from/valid_to/observed_at/source/lang. Returns the per-row
        outcome list, or None when the binary has no validity op (an older
        organ must degrade to the in-memory ledger, never silently drop a
        claim: the caller checks for None).
        """
        claims = list(claims or ())
        if not claims:
            return []
        if not self._supports("claim_ingest"):
            return None
        resp = self._call({"op": "claim_ingest", "owner": self._owner(owner),
                           "claims": claims}, raise_errors=True)
        return (resp or {}).get("results")

    def as_of(self, t, subject=None, relation=None, owner=None):
        """Claims believed at instant ``t``; a whole owner scope without a key."""
        if not self._supports("as_of"):
            return None
        req = {"op": "as_of", "owner": self._owner(owner), "t": int(t)}
        if subject is not None:
            req["subject"] = subject
        if relation is not None:
            req["relation"] = relation
        resp = self._call(req)
        return None if resp is None else resp.get("claims") or []

    def chain(self, claim_id, owner=None):
        """The supersession chain containing a claim, oldest first.

        An unknown id, or one belonging to another owner, is an empty
        chain: an id is not a capability and the reply does not say which
        case it was.
        """
        if not self._supports("chain"):
            return None
        resp = self._call({"op": "chain", "owner": self._owner(owner),
                           "id": int(claim_id)})
        return None if resp is None else resp.get("chain") or []

    def conflicts(self, owner=None):
        """Open key groups whose values disagree: never a silent pick."""
        if not self._supports("conflicts"):
            return None
        resp = self._call({"op": "conflicts", "owner": self._owner(owner)})
        return None if resp is None else resp.get("conflicts") or []

    def certain(self, t, owner=None):
        """Certain answers at ``t``: {"certain": [...], "undetermined": [...]}.

        A key with one live value is certain; a key with several is listed as
        undetermined with every competing claim, so a caller can abstain or
        ask instead of picking one.
        """
        if not self._supports("certain"):
            return None
        resp = self._call({"op": "certain", "owner": self._owner(owner),
                           "t": int(t)})
        if resp is None:
            return None
        return {"certain": resp.get("certain") or [],
                "undetermined": resp.get("undetermined") or []}

    def claim_revoke(self, claim_id, t, owner=None):
        """Withdraw a claim from ``t`` on (kept for history)."""
        if not self._supports("claim_revoke"):
            return None
        resp = self._call({"op": "claim_revoke", "owner": self._owner(owner),
                           "id": int(claim_id), "t": int(t)}, raise_errors=True)
        return None if resp is None else bool(resp.get("revoked"))

    def validity_stats(self):
        if not self._supports("validity_stats"):
            return None
        return self._call({"op": "validity_stats"})

    def validity_compact(self):
        if not self._supports("validity_compact"):
            return None
        return self._call({"op": "validity_compact"}, raise_errors=True)
    def events(self, mode, text, k=10, scope=None, as_of=0, answer=None):
        """Structured event/timeline memory from the Rust organ, or None.

        `mode` is search, profile, aggregate, timeline, claims or check. A
        `check` request also carries the candidate `answer` and returns a
        verdict with an optional better value and the provenance refs.
        `scope` is the organ scope dict (doc_ids/collections/owners/tags_any/
        after/before); `as_of` is a YYYYMMDD read date for bi-temporal reads.
        None means the binary predates the op or the daemon is gone: callers
        keep their existing path.
        """
        p = self._daemon()
        if p is None or "events" not in (self._caps or ()):
            return None
        obj = {"op": "events", "mode": mode, "text": text, "k": int(k)}
        if scope:
            obj["scope"] = scope
        if as_of:
            obj["as_of"] = int(as_of)
        if answer is not None:
            obj["answer"] = answer
        resp = self._call(obj)
        return resp if isinstance(resp, dict) and "error" not in resp else None

    def ingest(self, *paths):
        resp = self._call({"op": "ingest", "paths": [str(p) for p in paths]})
        if resp is not None:
            self._invalidate_queries()
            return resp.get("ingested", [])
        self.ensure()
        r = subprocess.run(
            [self.binary, "ingest", self.archive, *[str(p) for p in paths]],
            check=True, capture_output=True, text=True)
        self._invalidate_queries()
        return r.stdout.strip().splitlines()

    def py_stems(self):
        """Set of Python-compatible stems over the whole archive.

        The daemon answers a delta since the last call: the vocabulary only
        grows, so an ingest transfers the new stems instead of the whole list
        (156 KB per ingest on a 948-doc archive). The cache is per archive
        path, keyed by the archive epoch the daemon reports, and replaced
        whenever the daemon says the generation went backwards (archive
        rebuilt) or the epoch changed.
        """
        with _STEM_CACHE_LOCK:
            cached = _STEM_CACHE.get(self.archive)
            obj = {"op": "py_stems"}
            if cached is not None:
                obj["since"] = cached[1]
            resp = self._call(obj)
            if resp is not None and "stems" in resp:
                epoch = resp.get("epoch", "")
                gen = int(resp.get("gen", 0))
                got = set(resp.get("stems", []))
                if (cached is None or resp.get("reset")
                        or cached[0] != epoch or cached[1] > gen):
                    stems = got
                else:
                    stems = cached[2] | got
                # A pre-epoch archive has no identity to key a cache on: a
                # re-created archive at the same path could reuse the entry.
                if epoch:
                    _STEM_CACHE[self.archive] = (epoch, gen, stems)
                return set(stems)
        r = subprocess.run([self.binary, "py-stems", self.archive],
                           check=True, capture_output=True, text=True)
        return set(json.loads(r.stdout))

    def find_definition(self, name):
        """{doc_id, version, section, text} of the section defining
        `name` (def/class), or None when nothing defines it.

        Raises OrganError when the organ itself failed: a crash is not an
        absence, and the caller must abstain by name instead of answering
        from unrelated retrieval.
        """
        resp = self._call({"op": "find_definition", "name": name},
                          raise_errors=True)
        if resp is None:
            try:
                r = subprocess.run(
                    [self.binary, "find-definition", self.archive, name],
                    capture_output=True, text=True)
            except OSError as exc:
                raise OrganError("organ unavailable: %s" % exc) from exc
            if r.returncode != 0:
                detail = (r.stderr or r.stdout or "").strip().splitlines()
                raise OrganError("find-definition failed (exit %d): %s" % (
                    r.returncode, detail[-1][:300] if detail else "no output"))
            try:
                resp = json.loads(r.stdout)
            except ValueError as exc:
                raise OrganError(
                    "find-definition returned non-JSON: %s"
                    % r.stdout.strip()[:200]) from exc
        return resp if resp.get("found") else None

    def has_terms(self, text):
        """True/False: every token of `text` is attested in the archive.

        None when the binary predates the op: the caller must then keep its
        old path rather than read "unknown" as "absent".
        """
        p = self._daemon()
        # Only ask a daemon that advertised the op: an older one would refuse
        # it, and a refused request kills the daemon for every later call.
        if p is not None and "has_terms" in (self._caps or ()):
            resp = self._call({"op": "has_terms", "text": text})
            if resp is not None and "present" in resp:
                return bool(resp["present"])
        try:
            r = subprocess.run([self.binary, "has-terms", self.archive, text],
                               capture_output=True, text=True)
        except OSError:
            return None
        if r.returncode != 0:
            return None
        out = r.stdout.strip().lower()
        return True if out == "true" else (False if out == "false" else None)

    def ingest_blobs(self, items):
        """items: [(doc_id, data_bytes)] -> list of 'id@vN (...)' lines."""
        resp = self._call({"op": "ingest_blobs", "items": [
            {"doc_id": d, "content_b64": base64.b64encode(b).decode()}
            for d, b in items]})
        if resp is not None:
            self._invalidate_queries()
            return resp.get("ingested", [])
        self.ensure()
        lines = []
        for doc_id, data in items:
            with tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False) as f:
                f.write(data)
                tmp = f.name
            try:
                r = subprocess.run([self.binary, "ingest", self.archive, tmp,
                                    "--id", doc_id],
                                   check=True, capture_output=True, text=True)
            finally:
                os.unlink(tmp)
            lines.extend(r.stdout.strip().splitlines())
        self._invalidate_queries()
        return lines

    def sections(self):
        resp = self._call({"op": "sections"})
        if resp is not None:
            return resp.get("sections", [])
        r = subprocess.run([self.binary, "sections", self.archive],
                           check=True, capture_output=True, text=True)
        return json.loads(r.stdout)

    def ppr_info(self):
        """PPR channel knobs, counters and per-shard graph state.

        None when the binary predates the op; the JSON is the daemon's
        ``ppr_info`` reply (or the ``ppr-info`` CLI output).
        """
        p = self._daemon()
        if p is not None and "ppr_info" in (self._caps or ()):
            resp = self._call({"op": "ppr_info"})
            if resp is not None:
                return resp
        try:
            r = subprocess.run([self.binary, "ppr-info", self.archive],
                               capture_output=True, text=True)
        except OSError:
            return None
        if r.returncode != 0:
            return None
        try:
            return json.loads(r.stdout)
        except ValueError:
            return None

    def ppr_rebuild(self):
        """Force every shard's PPR graph to be rebuilt; returns the info."""
        p = self._daemon()
        if p is not None and "ppr_rebuild" in (self._caps or ()):
            resp = self._call({"op": "ppr_rebuild"})
            if resp is not None:
                return resp
        try:
            r = subprocess.run([self.binary, "ppr-rebuild", self.archive],
                               capture_output=True, text=True)
        except OSError:
            return None
        if r.returncode != 0:
            return None
        try:
            return json.loads(r.stdout)
        except ValueError:
            return None

    def ppr_search(self, query, k=10, doc_ids=None):
        """The PPR channel alone: hits with SourceRef provenance.

        Requires REBAR_PPR=1 in the daemon's environment; an empty list is
        an honest "no entity seeds", not an unavailable op.
        """
        obj = {"op": "ppr_search", "query": query, "k": k}
        if doc_ids:
            obj["scope"] = {"doc_ids": list(doc_ids)}
        p = self._daemon()
        if p is not None and "ppr_search" in (self._caps or ()):
            resp = self._call(obj)
            if resp is not None:
                return resp
        cmd = [self.binary, "ppr", self.archive, query, "--k", str(k), "--json"]
        if doc_ids:
            cmd += ["--doc", doc_ids[0]]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except OSError:
            return None
        if r.returncode != 0:
            return None
        try:
            return json.loads(r.stdout)
        except ValueError:
            return None

    def fetch_bytes(self, doc_id, version, start, end):
        key = (doc_id, version, start, end)
        cached = self._fetch_cache.get(key)
        if cached is not None:
            return cached
        resp = self._call({"op": "fetch", "doc_id": doc_id, "version": version,
                           "start": start, "end": end})
        if resp is not None:
            data = base64.b64decode(resp["bytes_b64"])
        else:
            r = subprocess.run([self.binary, "fetch", self.archive,
                                f"{doc_id}@{version}", str(start), str(end)],
                               check=True, capture_output=True)
            data = r.stdout
        self._fetch_cache.put(key, data)
        return data

    def fetch_many(self, refs):
        """Fetch several (doc_id, version, start, end) ranges in one daemon
        call. Returns bytes in request order, or None when the daemon is
        unavailable so callers can fall back to fetch_bytes per range."""
        if not refs:
            return []
        keys = [(d, v, s, e) for d, v, s, e in refs]
        cached = [self._fetch_cache.get(k) for k in keys]
        if all(c is not None for c in cached):
            return cached
        resp = self._call({"op": "fetch_many",
                           "refs": [{"doc_id": d, "version": v, "start": s, "end": e}
                                    for d, v, s, e in keys]})
        if resp is None:
            return None
        blobs = resp.get("blobs") or []
        if len(blobs) != len(keys):
            return None
        out = []
        for k, b in zip(keys, blobs):
            data = base64.b64decode(b)
            self._fetch_cache.put(k, data)
            out.append(data)
        return out

    def join_on_record_spans(self, stems, headers, doc_ids=None):
        """The consumer's exact join verdict over its spans.

        `headers` maps doc id to the synthetic `### file (kind)` line, so the
        Rust rule sees the same span bytes as `consumer_text.join_on_record`
        (header line included, windows aligned to the span start) and is
        limited to `doc_ids`. Returns True/False, or None without a daemon.
        """
        resp = self._call({"op": "join_on_record_spans", "stems": list(stems),
                           "headers": [[d, h] for d, h in sorted(headers.items())],
                           "doc_ids": list(doc_ids or [])})
        if resp is None:
            return None
        return bool(resp.get("join"))

    def count_spans(self, stems, headers, doc_ids=None):
        """Spans covering every stem under the consumer's count rule.

        `headers` maps doc id to the synthetic `### file (kind)` line the
        consumer prepends to each span, so the Rust scan sees the same bytes
        as the Python loop. Returns None when the daemon is unavailable.
        """
        resp = self._call({"op": "count_spans", "stems": list(stems),
                           "headers": [[d, h] for d, h in sorted(headers.items())],
                           "doc_ids": list(doc_ids or [])})
        if resp is None:
            return None
        return int(resp.get("count", 0))

    def join_record_multi(self, stems, headers=None, doc_ids=None):
        """Cross-document multi-span join with its evidence.

        Returns the Rust `MultiJoin` object (`join`, `spans`, `missing`,
        `disconnected`, `conflicts`) or None when the daemon is unavailable
        or predates the op. `headers` maps doc id to the synthetic
        `### file (kind)` line, so the span text is the consumer's.
        """
        obj = {"op": "join_multi", "stems": list(stems)}
        if headers:
            obj["headers"] = [[d, h] for d, h in sorted(headers.items())]
        if doc_ids:
            obj["doc_ids"] = list(doc_ids)
        return self._call(obj)

    def join_on_record(self, stems):
        """True/False co-occurrence verdict, or None if unavailable."""
        key = tuple(sorted(stems))
        cached = self._join_cache.get(key)
        if cached is not None:
            return cached
        resp = self._call({"op": "join_on_record", "stems": list(key)})
        if resp is not None:
            verdict = bool(resp.get("join"))
            self._join_cache.put(key, verdict)
            return verdict
        try:
            r = subprocess.run([self.binary, "join-on-record", self.archive,
                                *key],
                               check=True, capture_output=True, text=True)
            verdict = bool(json.loads(r.stdout).get("join"))
            self._join_cache.put(key, verdict)
            return verdict
        except Exception:
            return None

    def close(self):
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.stdin.close()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        for cache in (self._fetch_cache, self._search_cache,
                      self._context_cache, self._join_cache):
            try:
                cache.clear()
            except Exception:
                pass

    def cache_report(self):
        """Live cache usage against the configured caps, for a health view."""
        return {
            "fetch": {"entries": len(self._fetch_cache),
                      "bytes": self._fetch_cache.nbytes,
                      "max_entries": _cache_value("fetch_entries"),
                      "max_bytes": _cache_value("fetch_bytes")},
            "search": {"entries": len(self._search_cache),
                       "max_entries": _cache_value("search_entries")},
            "join": {"entries": len(self._join_cache),
                     "max_entries": _cache_value("join_entries")},
            "configured": cache_configuration(),
        }

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def attach_to_ctx(ctx, paths, strip=None):
    """Ingest `paths` into the Rust archive and attach ctx["rust"] +
    ctx["rust_filemap"] {doc_id: basename} + ctx["_stemvocab"] (from
    Rust). Only when enabled, the binary exists, no strip transform is
    in play, and every path is a plain-text file (decoded formats keep
    the Python retrieval path). Returns True when attached; failures
    leave ctx on the Python path.
    """
    if strip is not None or not enabled():
        return False
    if not paths or not all(os.path.splitext(str(p))[1].lower() in _TEXT_EXTS
                             for p in paths):
        return False
    organ = RustOrgan.from_env()
    if organ is None:
        return False
    try:
        organ.ingest(*[str(p) for p in paths])
    except Exception as e:  # never break serving for the fast path
        print(f"rust_organ: ingest failed ({e}); Python path retained",
              file=sys.stderr)
        return False
    ctx["rust"] = organ
    ctx["rust_filemap"] = {}
    for p in paths:
        slug = os.path.splitext(os.path.basename(str(p)))[0].lower()
        # mirror Rust slugify closely enough for the common cases
        slug = "".join(c if (c.isalnum() or c in "-_") else "-" for c in slug)
        while "--" in slug:
            slug = slug.replace("--", "-")
        ctx["rust_filemap"][slug.strip("-") or "doc"] = os.path.basename(str(p))
    try:
        ctx["_stemvocab"] = organ.py_stems()
    except Exception:
        pass
    return True
