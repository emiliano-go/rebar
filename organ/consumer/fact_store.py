"""Python bridge to the Rust fact-object memory store (``factstore.rs``).

The store is an optional accelerator with a hard fallback rule: when the
shared library is missing, too old to export the fact symbols, or returns a
non-zero status, callers get ``None`` and run their existing memory path
unchanged. Nothing here changes an answer by itself.

Discovery is the same as ``memory_evidence._mem_lib``: ``REBAR_FASTPATH=0``
disables it, the library built beside the organ binary wins, then the repo
build output. The library is loaded once per process.

Wire format: UTF-8 JSON in, one UTF-8 buffer out (released with
``rb_free_u8``). Facts are objects with ``entity``/``relation``/``value``/
``date``/``source``/``precedence``/``text``; a row with only ``text`` is
ingested as verbatim sentences.
"""
from core_py.loud import fell_back as _fell_back
import ctypes
import json
import os
import threading

_LOCK = threading.Lock()
_LIB = None
_TRIED = False


def _candidates():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    out = [os.path.join(root, "organ-rs", "target", "release",
                       "librebar_organ.so")]
    bin_env = os.environ.get("REBAR_ORGAN_RS_BIN", "").strip()
    if bin_env:
        out.insert(0, os.path.join(os.path.dirname(os.path.abspath(bin_env)),
                                  "librebar_organ.so"))
    return out


def _lib():
    """The organ library when it exports the fact-store API, else None."""
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    with _LOCK:
        if _TRIED:
            return _LIB
        _TRIED = True
        if os.environ.get("REBAR_FASTPATH", "1") == "0":
            return None
        if os.environ.get("REBAR_FACTSTORE", "1") == "0":
            return None
        for cand in _candidates():
            if not cand or not os.path.exists(cand):
                continue
            try:
                lib = ctypes.CDLL(cand)
                if not hasattr(lib, "rb_factstore_new"):
                    continue
                _declare(lib)
                _LIB = lib
                return lib
            except Exception:
                _fell_back()
                continue
    return None


def _declare(lib):
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u8pp = ctypes.POINTER(u8p)
    lib.rb_free_u8.restype = None
    lib.rb_free_u8.argtypes = [u8p, ctypes.c_size_t]
    lib.rb_factstore_new.restype = ctypes.c_void_p
    lib.rb_factstore_new.argtypes = []
    lib.rb_factstore_free.restype = None
    lib.rb_factstore_free.argtypes = [ctypes.c_void_p]
    lib.rb_factstore_len.restype = ctypes.c_size_t
    lib.rb_factstore_len.argtypes = [ctypes.c_void_p]
    lib.rb_factstore_add_json.restype = ctypes.c_int
    lib.rb_factstore_add_json.argtypes = [ctypes.c_void_p, u8p, ctypes.c_size_t]
    lib.rb_factstore_add_text.restype = ctypes.c_int
    lib.rb_factstore_add_text.argtypes = [
        ctypes.c_void_p, u8p, ctypes.c_size_t, u8p, ctypes.c_size_t,
        u8p, ctypes.c_size_t]
    lib.rb_factstore_query_json.restype = ctypes.c_int
    lib.rb_factstore_query_json.argtypes = [
        ctypes.c_void_p, u8p, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.c_uint32, u8pp, ctypes.POINTER(ctypes.c_size_t)]
    lib.rb_factstore_serialize.restype = ctypes.c_int
    lib.rb_factstore_serialize.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, u8pp,
        ctypes.POINTER(ctypes.c_size_t)]
    lib.rb_factstore_load.restype = ctypes.c_int
    lib.rb_factstore_load.argtypes = [
        ctypes.c_void_p, u8p, ctypes.c_size_t, ctypes.c_uint32]
    lib.rb_factstore_stats_json.restype = ctypes.c_int
    lib.rb_factstore_stats_json.argtypes = [
        ctypes.c_void_p, u8pp, ctypes.POINTER(ctypes.c_size_t)]


def available():
    """True when the Rust fact store is usable in this process."""
    return _lib() is not None


def _take(lib, buf, n):
    """Copy one returned UTF-8 buffer, then release it in Rust."""
    try:
        if not buf or not n:
            return b""
        arr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8 * n))[0]
        return bytes(arr)
    finally:
        if buf:
            lib.rb_free_u8(buf, n)


class FactStore:
    """One Rust fact store, owned by this object.

    Use as a context manager or call ``close``; the finalizer is a safety
    net, not the contract.
    """

    def __init__(self, lib=None):
        self._lib = lib or _lib()
        if self._lib is None:
            raise RuntimeError("fact store library unavailable")
        self._h = self._lib.rb_factstore_new()
        if not self._h:
            raise RuntimeError("fact store allocation failed")

    # -- lifecycle
    def close(self):
        h, self._h = self._h, None
        if h:
            self._lib.rb_factstore_free(h)

    def __del__(self):
        try:
            self.close()
        except Exception:
            _fell_back()
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- calls
    def _buffer(self, data):
        data = bytes(data)
        return (ctypes.c_uint8 * max(1, len(data))).from_buffer_copy(
            data or b"\0"), len(data)

    def add_json(self, rows):
        """Add fact objects (dict or list of dicts). Returns False on error."""
        if not self._h:
            return False
        raw = json.dumps(rows, ensure_ascii=False).encode("utf-8")
        arr, n = self._buffer(raw)
        return self._lib.rb_factstore_add_json(self._h, arr, n) == 0

    def add_text(self, text, source="memory", date=""):
        """Ingest verbatim text as sentence-sized fact objects."""
        if not self._h:
            return False
        t, tn = self._buffer(str(text).encode("utf-8"))
        s, sn = self._buffer(str(source).encode("utf-8"))
        d, dn = self._buffer(str(date).encode("utf-8"))
        return self._lib.rb_factstore_add_text(self._h, t, tn, s, sn, d, dn) == 0

    def __len__(self):
        return int(self._lib.rb_factstore_len(self._h)) if self._h else 0

    def query(self, question, k=12, history=False):
        """Ranked fact objects for one question; [] on any failure."""
        if not self._h:
            return []
        q, qn = self._buffer(str(question).encode("utf-8"))
        buf = ctypes.POINTER(ctypes.c_uint8)()
        n = ctypes.c_size_t(0)
        rc = self._lib.rb_factstore_query_json(
            self._h, q, qn, int(k), 1 if history else 0,
            ctypes.byref(buf), ctypes.byref(n))
        if rc != 0:
            return []
        raw = _take(self._lib, buf, n.value)
        try:
            return json.loads(raw.decode("utf-8")) if raw else []
        except ValueError:
            return []

    def serialize(self, packed=False):
        """The whole store as bytes (portable JSON or packed binary)."""
        if not self._h:
            return b""
        buf = ctypes.POINTER(ctypes.c_uint8)()
        n = ctypes.c_size_t(0)
        rc = self._lib.rb_factstore_serialize(
            self._h, 1 if packed else 0, ctypes.byref(buf), ctypes.byref(n))
        if rc != 0:
            return b""
        return _take(self._lib, buf, n.value)

    def load(self, data, packed=False):
        """Replace the store contents from a serialized payload."""
        if not self._h:
            return False
        arr, n = self._buffer(data)
        return self._lib.rb_factstore_load(
            self._h, arr, n, 1 if packed else 0) == 0

    def stats(self):
        if not self._h:
            return {}
        buf = ctypes.POINTER(ctypes.c_uint8)()
        n = ctypes.c_size_t(0)
        rc = self._lib.rb_factstore_stats_json(
            self._h, ctypes.byref(buf), ctypes.byref(n))
        if rc != 0:
            return {}
        raw = _take(self._lib, buf, n.value)
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            return {}


def open_store():
    """A FactStore, or None when the Rust store is unavailable."""
    try:
        return FactStore() if available() else None
    except Exception:
        _fell_back()
        return None


def rank_items(question, items, k=16):
    """Rank verbatim items with the fact store: ``[(score, key, hit)]``.

    ``items`` is an iterable of ``(key, text, date)``. Every item is stored as
    one verbatim fact object with ``key`` as its provenance, so a hit maps
    back to exactly the caller's item. Returns ``[]`` - the caller's existing
    path then runs unchanged - when the library is absent or any call fails.
    """
    store = open_store()
    if store is None:
        return []
    try:
        rows = [{"text": str(text), "source": str(key), "date": str(date or "")}
                for key, text, date in items]
        if not rows or not store.add_json(rows):
            return []
        out = []
        for hit in store.query(question, k):
            score = float(hit.get("score") or 0.0)
            for src in hit.get("sources") or []:
                try:
                    key = int(src)
                except (TypeError, ValueError):
                    continue
                out.append((score, key, hit))
        return out
    except Exception:
        _fell_back()
        return []
    finally:
        store.close()


def fact_order(question, sentences):
    """Sentence indices from the fact store, best first."""
    got = rank_items(question, [(i, s, "") for i, s in enumerate(sentences)])
    best = {}
    for score, i, _hit in got:
        if i not in best or score > best[i]:
            best[i] = score
    return sorted(best, key=lambda i: -best[i])


def fact_ranked(question, sents):
    """rank_evidence-shaped rows from the fact store, or [].

    ``sents`` rows are ``(date, role, sentence, index)``; a date may be the
    archive's ``(y, m, d, hh, mm)`` tuple or None.
    """
    items = []
    for i, row in enumerate(sents):
        date = row[0]
        if isinstance(date, tuple):
            date = ("%04d-%02d-%02d" % date[:3]) if len(date) >= 3 else ""
        items.append((i, row[2], date or ""))
    got = rank_items(question, items)
    best = {}
    for score, i, _hit in got:
        if i not in best or score > best[i]:
            best[i] = score
    order = sorted(best, key=lambda i: -best[i])
    return [(best[i], 1, sents[i][0], sents[i][1], sents[i][2], sents[i][3])
            for i in order]


def supplement(ranked, extra, cap=8):
    """Append fact rows scaled below the top ranked row.

    They can enter ``best_answer``'s support pool but never displace the
    best existing row; the original order is preserved.
    """
    if not ranked or not extra:
        return ranked
    seen = {r[5] for r in ranked}
    top = ranked[0][0]
    scale = max(extra[0][0], 1e-9)
    for row in extra[:cap]:
        if row[5] in seen:
            continue
        seen.add(row[5])
        ranked.append((top * 0.5 * row[0] / scale, 1, row[2], row[3],
                       row[4], row[5]))
    return ranked
