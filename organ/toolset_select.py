"""Set-level tool selection: the Python consumer of the Rust organ.

The Rust organ (``organ-rs/src/toolset.rs``) scores a *set* of tools jointly
against a query, over a co-invocation hypergraph: pairs, triples and larger
workflows carry different evidence, and each cardinality has its own weight.
This module marshals a tool menu through the C ABI
(``organ-rs/src/ffi_toolset.rs``) and carries a pure-Python fallback that
reads the same saved model, so a checkout without a built library still
scores - and the two implementations are parity-tested against each other.

Nothing here knows a benchmark: a tool is its own name/description/parameter
tokens, and the graph is whatever co-invocation the caller observed.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import ctypes
import json
import math
import os
import struct
import zlib
from typing import Iterable, Optional, Sequence

#: Same defaults as the Rust organ.
DEFAULT_DIM = 24
DEFAULT_BUCKETS = 2048
DEFAULT_MAX_SET = 6
PAIR_DIM = 16
TRI_BUCKETS = 8192
MAGIC = b"RBSET1\0\0"

_MASK = (1 << 64) - 1


class ToolSetUnavailable(RuntimeError):
    """Raised when an operation needs the Rust organ and it is absent."""


# -- tokenisation -----------------------------------------------------------

def _name_tokens(text: object) -> list[str]:
    """Words of an identifier: separators and camelCase both split."""
    import re
    text = str(text or "")
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", text)
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _fold(token: str) -> str:
    tok = str(token or "")
    if len(tok) < 4 or tok.endswith(("ss", "us", "is")):
        return tok
    if tok.endswith("ies"):
        return tok[:-3] + "y"
    if tok.endswith("es") and tok[-3] in "sxzh":
        return tok[:-2]
    if tok.endswith("s"):
        return tok[:-1]
    return tok


def match_tokens(text: object) -> list[str]:
    """Tokens for evidence matching: the words plus their plural folds."""
    out: list[str] = []
    for token in _name_tokens(text):
        if token not in out:
            out.append(token)
        folded = _fold(token)
        if folded not in out:
            out.append(folded)
    return out


def token_id(token: str) -> int:
    """Stable 32-bit id for one token (CRC32; identical across processes)."""
    return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF


def text_tokens(text: object) -> list[int]:
    return [token_id(t) for t in match_tokens(text)]


def spec_tokens(spec: object) -> list[int]:
    """Token ids of one function spec: name, description, params, enums.

    Accepts the normalised function dict the BFCL runner uses, or the
    ``(function, arg_map, dropped)`` triple ``_spec_entry`` returns.
    """
    if isinstance(spec, (tuple, list)):
        spec = spec[0] if spec else {}
    if not isinstance(spec, dict):
        return text_tokens(spec)
    parts: list[object] = [spec.get("name") or spec.get("function") or ""]
    desc = spec.get("description")
    if desc:
        parts.append(desc)
    params = spec.get("parameters") or spec.get("inputSchema") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    if isinstance(props, dict):
        for pname, pdecl in props.items():
            parts.append(pname)
            if isinstance(pdecl, dict):
                if pdecl.get("description"):
                    parts.append(pdecl["description"])
                enum = pdecl.get("enum")
                if isinstance(enum, list):
                    parts.extend(enum)
    elif params:
        parts.append(json.dumps(params, sort_keys=True))
    out: list[int] = []
    for part in parts:
        out.extend(text_tokens(part))
    return out


# -- deterministic hashes, shared with the Rust organ ------------------------

def _splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def _hash_set(members: Sequence[int]) -> int:
    h = 0x517CC1B727220A95
    for m in members:
        h = _splitmix(h ^ ((int(m) + 1) & _MASK))
    return h


def _set_key(members: Sequence[int]) -> int:
    key = _hash_set(members)
    tag = (len(members) * 0x9E3779B97F4A7C15) & _MASK
    return _splitmix(key ^ tag)


def _hash3(a: int, b: int, c: int) -> int:
    h = _splitmix(int(a) & _MASK)
    h = _splitmix(h ^ (int(b) & _MASK))
    return _splitmix(h ^ (int(c) & _MASK))


# -- shared scoring math ----------------------------------------------------

class _Model:
    """The parameters one saved model carries, for the Python fallback."""

    def __init__(self, path: str):
        with open(path, "rb") as f:
            buf = f.read()
        if buf[:8] != MAGIC:
            raise ValueError("not a toolset model: %r" % buf[:8])
        pos = 8

        def u32():
            nonlocal pos
            (v,) = struct.unpack_from("<I", buf, pos)
            pos += 4
            return v

        def u64():
            nonlocal pos
            (v,) = struct.unpack_from("<Q", buf, pos)
            pos += 8
            return v

        def f32():
            nonlocal pos
            (v,) = struct.unpack_from("<f", buf, pos)
            pos += 4
            return v

        self.dim = u32()
        self.buckets = u32()
        self.max_set = u32()
        n_tools = u32()
        n_cooc = u32()
        n_support = u32()
        self.n_edges = u64()
        self.emb = [f32() for _ in range(self.buckets * self.dim)]
        self.tools: list[list[int]] = []
        for _ in range(n_tools):
            n = u32()
            self.tools.append([u32() for _ in range(n)])
        self.bias = [f32() for _ in range(n_tools)]
        self.pair_a = [f32() for _ in range(n_tools * PAIR_DIM)]
        self.pair_b = [f32() for _ in range(n_tools * PAIR_DIM)]
        self.tri = [f32() for _ in range(TRI_BUCKETS)]
        self.w_lex = f32()
        self.w_co = f32()
        self.w_supp = f32()
        self.w_hyper = []
        self.pair_w = []
        self.triple_w = []
        self.card_bias = []
        for _k in range(self.max_set + 1):
            self.w_hyper.append(f32())
            self.pair_w.append(f32())
            self.triple_w.append(f32())
            self.card_bias.append(f32())
        self.deg = [u32() for _ in range(n_tools)]
        self.cooc: dict[tuple[int, int], int] = {}
        for _ in range(n_cooc):
            a, b, c = u32(), u32(), u32()
            self.cooc[(min(a, b), max(a, b))] = c
        self.support: dict[int, int] = {}
        for _ in range(n_support):
            h = u64()
            self.support[h] = u32()
        self.tv = [self._token_vec(t) for t in self.tools]

    def _token_vec(self, tokens: Sequence[int]) -> list[float]:
        v = [0.0] * self.dim
        if not tokens:
            return v
        for t in tokens:
            b = int(t) % self.buckets
            base = b * self.dim
            for d in range(self.dim):
                v[d] += self.emb[base + d]
        inv = 1.0 / len(tokens)
        v = [x * inv for x in v]
        return _norm(v)

    def query_vec(self, tokens: Sequence[int]) -> list[float]:
        return self._token_vec(tokens)

    def _cooc_feature(self, i: int, j: int) -> float:
        c = float(self.cooc.get((min(i, j), max(i, j)), 0))
        if c == 0.0:
            return 0.0
        m = float(min(self.deg[i], self.deg[j]))
        return math.log(1.0 + c) / (1.0 + math.log(1.0 + m))

    def _pair_score(self, i: int, j: int) -> tuple[float, float]:
        ii, jj = i * PAIR_DIM, j * PAIR_DIM
        a_i = self.pair_a[ii:ii + PAIR_DIM]
        b_i = self.pair_b[ii:ii + PAIR_DIM]
        a_j = self.pair_a[jj:jj + PAIR_DIM]
        b_j = self.pair_b[jj:jj + PAIR_DIM]
        return (_dot(a_i, b_j) + _dot(a_j, b_i), self._cooc_feature(i, j))

    @staticmethod
    def _lex(q: Sequence[int], t: Sequence[int]) -> float:
        if not q or not t:
            return 0.0
        shared = sum(1 for tok in t if tok in q)
        return shared / math.sqrt(len(q) * len(t))

    def _support_count(self, members: Sequence[int]) -> int:
        key = sorted(set(members))
        return self.support.get(_set_key(key), 0)

    def score_set(self, q: Sequence[int], members: Sequence[int]) -> float:
        valid = sorted({int(t) for t in members if 0 <= int(t) < len(self.tools)})
        if not valid:
            return 0.0
        k = min(len(valid), self.max_set)
        qv = self.query_vec(q)
        sum_unary = 0.0
        for t in valid:
            ti = int(t)
            u = _dot(qv, self.tv[ti]) + self.bias[ti] + self.w_lex * self._lex(q, self.tools[ti])
            sum_unary += u
        pair_sum = 0.0
        n_pairs = 0
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                s, c = self._pair_score(valid[i], valid[j])
                pair_sum += s + self.w_co * c
                n_pairs += 1
        triple_sum = 0.0
        n_triples = 0
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                for l in range(j + 1, len(valid)):
                    triple_sum += self.tri[_hash3(valid[i], valid[j], valid[l]) % TRI_BUCKETS]
                    n_triples += 1
        set_repr = [0.0] * self.dim
        for t in valid:
            for d in range(self.dim):
                set_repr[d] += self.tv[int(t)][d] / len(valid)
        set_repr = _norm(set_repr)
        hyper = _dot(qv, set_repr)
        support_ln = math.log(1.0 + self._support_count(valid))
        return (sum_unary
                + self.pair_w[k] * (pair_sum / max(1, n_pairs))
                + self.triple_w[k] * (triple_sum / max(1, n_triples))
                + self.w_hyper[k] * hyper
                + self.card_bias[k]
                + self.w_supp * support_ln)

    def select(self, q: Sequence[int], menu: Sequence[int], k: int,
               top_n: int) -> list[tuple[list[int], float]]:
        k = max(1, min(int(k), self.max_set))
        menu_sorted = sorted({int(t) for t in menu if 0 <= int(t) < len(self.tools)})
        if not menu_sorted:
            return []
        beam: list[tuple[list[int], float]] = [([], 0.0)]
        width = max(top_n, 8) * 2
        for _ in range(k):
            cand: list[tuple[list[int], float]] = []
            for members, _s in beam:
                last = members[-1] if members else None
                for t in menu_sorted:
                    if last is not None and t <= last:
                        continue
                    nxt = members + [t]
                    cand.append((nxt, self.score_set(q, nxt)))
            cand.sort(key=lambda x: -x[1])
            seen = set()
            uniq = []
            for members, score in cand:
                key = tuple(members)
                if key in seen:
                    continue
                seen.add(key)
                uniq.append((members, score))
            beam = uniq[:width]
            if not beam:
                break
        return beam[:top_n]

    def rank(self, q: Sequence[int], menu: Sequence[int], k: int,
             beam: int) -> list[tuple[int, float]]:
        top = self.select(q, menu, k, max(1, beam))
        best = {int(t): float("-inf") for t in menu}
        for members, score in top:
            for t in members:
                if score > best[t]:
                    best[t] = score
        qv = self.query_vec(q)
        out: list[tuple[int, float]] = []
        for t in menu:
            s = best[int(t)]
            if math.isfinite(s):
                out.append((int(t), s))
            elif 0 <= int(t) < len(self.tools):
                ti = int(t)
                out.append((ti, _dot(qv, self.tv[ti]) + self.bias[ti]
                            + self.w_lex * self._lex(q, self.tools[ti])))
            else:
                out.append((int(t), float("-inf")))
        out.sort(key=lambda x: -x[1])
        return out


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(_dot(v, v))
    if n > 1e-9:
        return [x / n for x in v]
    return v


# -- Rust backend -----------------------------------------------------------

_LIB = None
_LIB_TRIED = False


def _lib_paths() -> list[str]:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = []
    env = os.environ.get("REBAR_TOOLSET_LIB", "").strip()
    if env:
        cands.append(env)
    cands.append(os.path.join(root, "organ-rs", "target", "release",
                              "librebar_organ.so"))
    organ_bin = os.environ.get("REBAR_ORGAN_RS_BIN", "").strip()
    if organ_bin:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(organ_bin)),
                                  "librebar_organ.so"))
    return cands


def _lib():
    """The organ library with the toolset ABI, or None."""
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if os.environ.get("REBAR_FASTPATH", "1").strip() == "0":
        return None
    for cand in _lib_paths():
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.rb_toolset_new.restype = ctypes.c_void_p
            lib.rb_toolset_new.argtypes = [ctypes.c_uint32, ctypes.c_uint32,
                                           ctypes.c_uint32]
            lib.rb_toolset_free.restype = None
            lib.rb_toolset_free.argtypes = [ctypes.c_void_p]
            lib.rb_toolset_intern_tool.restype = ctypes.c_int
            lib.rb_toolset_intern_tool.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32)]
            lib.rb_toolset_add_hyperedge.restype = ctypes.c_int
            lib.rb_toolset_add_hyperedge.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
            lib.rb_toolset_add_example.restype = ctypes.c_int
            lib.rb_toolset_add_example.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
            lib.rb_toolset_train.restype = ctypes.c_int
            lib.rb_toolset_train.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_float,
                ctypes.c_uint64, ctypes.c_float, ctypes.c_float]
            lib.rb_toolset_rank.restype = ctypes.c_int
            lib.rb_toolset_rank.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float)]
            lib.rb_toolset_select.restype = ctypes.c_int
            lib.rb_toolset_select.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float)]
            lib.rb_toolset_score_set.restype = ctypes.c_int
            lib.rb_toolset_score_set.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float)]
            lib.rb_toolset_stats.restype = ctypes.c_int
            lib.rb_toolset_stats.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
            lib.rb_toolset_save.restype = ctypes.c_int
            lib.rb_toolset_save.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t]
            lib.rb_toolset_load.restype = ctypes.c_void_p
            lib.rb_toolset_load.argtypes = [
                ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t]
            _LIB = lib
            return lib
        except Exception:
            _fell_back()
            continue
    return None


def rust_available() -> bool:
    return _lib() is not None


def _u32_array(values: Sequence[int]):
    a = (ctypes.c_uint32 * max(1, len(values)))()
    for i, v in enumerate(values):
        a[i] = int(v) & 0xFFFFFFFF
    return a


class _RustBackend:
    """ctypes marshalling onto the organ's toolset ABI."""

    def __init__(self, handle, owned: bool = True):
        self._h = handle
        self._owned = owned

    @classmethod
    def create(cls, dim: int = DEFAULT_DIM, buckets: int = DEFAULT_BUCKETS,
               max_set: int = DEFAULT_MAX_SET) -> "_RustBackend":
        lib = _lib()
        if lib is None:
            raise ToolSetUnavailable("librebar_organ.so with the toolset ABI")
        h = lib.rb_toolset_new(dim, buckets, max_set)
        if not h:
            raise ToolSetUnavailable("rb_toolset_new returned null")
        return cls(h)

    @classmethod
    def load(cls, path: str) -> "_RustBackend":
        lib = _lib()
        if lib is None:
            raise ToolSetUnavailable("librebar_organ.so with the toolset ABI")
        raw = os.fsencode(path)
        arr = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        h = lib.rb_toolset_load(arr, len(raw))
        if not h:
            raise ToolSetUnavailable("could not load toolset model %s" % path)
        return cls(h)

    def intern_tool(self, tokens: Sequence[int]) -> int:
        out = ctypes.c_uint32(0)
        rc = _lib().rb_toolset_intern_tool(self._h, _u32_array(tokens),
                                          len(tokens), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError("rb_toolset_intern_tool rc=%d" % rc)
        return int(out.value)

    def add_hyperedge(self, tools: Sequence[int]) -> None:
        rc = _lib().rb_toolset_add_hyperedge(self._h, _u32_array(tools), len(tools))
        if rc != 0:
            raise RuntimeError("rb_toolset_add_hyperedge rc=%d" % rc)

    def add_example(self, query: Sequence[int], menu: Sequence[int],
                    gold: Sequence[int]) -> None:
        rc = _lib().rb_toolset_add_example(
            self._h, _u32_array(query), len(query),
            _u32_array(menu), len(menu), _u32_array(gold), len(gold))
        if rc != 0:
            raise RuntimeError("rb_toolset_add_example rc=%d" % rc)

    def train(self, epochs: int = 20, lr: float = 0.2, seed: int = 7,
              beta: float = 0.3, l2: float = 1e-4) -> int:
        return int(_lib().rb_toolset_train(self._h, epochs, lr, seed, beta, l2))

    def score_set(self, query: Sequence[int], members: Sequence[int]) -> float:
        out = ctypes.c_float(0.0)
        rc = _lib().rb_toolset_score_set(
            self._h, _u32_array(query), len(query),
            _u32_array(members), len(members), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError("rb_toolset_score_set rc=%d" % rc)
        return float(out.value)

    def rank(self, query: Sequence[int], menu: Sequence[int], k: int = 4,
             beam: int = 8) -> list[tuple[int, float]]:
        n = len(menu)
        order = (ctypes.c_uint32 * max(1, n))()
        scores = (ctypes.c_float * max(1, n))()
        got = _lib().rb_toolset_rank(self._h, _u32_array(query), len(query),
                                     _u32_array(menu), n, k, beam, order, scores)
        if got < 0:
            raise RuntimeError("rb_toolset_rank rc=%d" % got)
        return [(int(order[i]), float(scores[i])) for i in range(got)]

    def select(self, query: Sequence[int], menu: Sequence[int], k: int = 4,
               top_n: int = 8) -> list[tuple[list[int], float]]:
        k = max(1, min(int(k), DEFAULT_MAX_SET))
        sets = (ctypes.c_uint32 * max(1, k * top_n))()
        scores = (ctypes.c_float * max(1, top_n))()
        got = _lib().rb_toolset_select(
            self._h, _u32_array(query), len(query), _u32_array(menu), len(menu),
            k, top_n, sets, k * top_n, scores)
        if got < 0:
            raise RuntimeError("rb_toolset_select rc=%d" % got)
        return [([int(sets[i * k + j]) for j in range(k)], float(scores[i]))
                for i in range(got)]

    def stats(self) -> tuple[int, int, int]:
        out = (ctypes.c_uint32 * 3)()
        rc = _lib().rb_toolset_stats(self._h, out, 3)
        if rc != 0:
            raise RuntimeError("rb_toolset_stats rc=%d" % rc)
        return int(out[0]), int(out[1]), int(out[2])

    def save(self, path: str) -> None:
        raw = os.fsencode(path)
        arr = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
        rc = _lib().rb_toolset_save(self._h, arr, len(raw))
        if rc != 0:
            raise RuntimeError("rb_toolset_save rc=%d" % rc)

    def close(self) -> None:
        if self._h and self._owned:
            _lib().rb_toolset_free(self._h)
        self._h = None
        self._owned = False

    def __del__(self):
        try:
            self.close()
        except Exception:
            _fell_back()
            pass


class ToolSetSelector:
    """One toolset organ: Rust ABI when present, Python fallback otherwise.

    ``backend='rust'`` trains and scores, ``backend='python'`` reads a saved
    model and scores only, ``backend='auto'`` prefers Rust and falls back.
    """

    def __init__(self, backend: str = "auto", path: Optional[str] = None,
                 dim: int = DEFAULT_DIM, buckets: int = DEFAULT_BUCKETS,
                 max_set: int = DEFAULT_MAX_SET):
        self.backend = None
        self._path = path
        self._py_model = None
        want = backend
        if want in ("auto", "rust"):
            if rust_available():
                if path:
                    self.backend = _RustBackend.load(path)
                else:
                    self.backend = _RustBackend.create(dim, buckets, max_set)
            elif want == "rust":
                raise ToolSetUnavailable("librebar_organ.so with the toolset ABI")
        if self.backend is None:
            if not path:
                raise ToolSetUnavailable(
                    "the Python fallback needs a saved model (path=...)")
            self._py_model = _Model(path)
            self.backend = "python"
        elif path and backend == "auto":
            # Keep the fallback ready for parity checks on the same model.
            try:
                self._py_model = _Model(path)
            except Exception:
                _fell_back()
                self._py_model = None

    # -- data ---------------------------------------------------------
    def intern_tool(self, tokens: Sequence[int]) -> int:
        if not isinstance(self.backend, _RustBackend):
            raise ToolSetUnavailable("intern_tool needs the Rust organ")
        return self.backend.intern_tool(tokens)

    def intern_spec(self, spec: object) -> int:
        return self.intern_tool(spec_tokens(spec))

    def add_hyperedge(self, tools: Sequence[int]) -> None:
        if not isinstance(self.backend, _RustBackend):
            raise ToolSetUnavailable("add_hyperedge needs the Rust organ")
        self.backend.add_hyperedge(tools)

    def add_example(self, query: Sequence[int], menu: Sequence[int],
                    gold: Sequence[int]) -> None:
        if not isinstance(self.backend, _RustBackend):
            raise ToolSetUnavailable("add_example needs the Rust organ")
        self.backend.add_example(query, menu, gold)

    def train(self, **kwargs) -> int:
        if not isinstance(self.backend, _RustBackend):
            raise ToolSetUnavailable("training needs the Rust organ")
        return self.backend.train(**kwargs)

    # -- scoring ------------------------------------------------------
    def score_set(self, query: Sequence[int], members: Sequence[int]) -> float:
        if isinstance(self.backend, _RustBackend):
            return self.backend.score_set(query, members)
        return self._py_model.score_set(query, members)

    def rank(self, query: Sequence[int], menu: Sequence[int], k: int = 4,
             beam: int = 8) -> list[tuple[int, float]]:
        if isinstance(self.backend, _RustBackend):
            return self.backend.rank(query, menu, k, beam)
        return self._py_model.rank(query, menu, k, beam)

    def select(self, query: Sequence[int], menu: Sequence[int], k: int = 4,
               top_n: int = 8) -> list[tuple[list[int], float]]:
        if isinstance(self.backend, _RustBackend):
            return self.backend.select(query, menu, k, top_n)
        return self._py_model.select(query, menu, k, top_n)

    def stats(self) -> tuple[int, int, int]:
        if isinstance(self.backend, _RustBackend):
            return self.backend.stats()
        m = self._py_model
        return len(m.tools), int(m.n_edges), 0

    # -- persistence --------------------------------------------------
    def save(self, path: str) -> None:
        if not isinstance(self.backend, _RustBackend):
            raise ToolSetUnavailable("save needs the Rust organ")
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.backend.save(path)

    def close(self) -> None:
        if isinstance(self.backend, _RustBackend):
            self.backend.close()


# -- opt-in switch ----------------------------------------------------------

def default_model_path() -> str:
    """The trained model: env override, then the working copy, then fixtures.

    ``models/`` is git-ignored, so a fresh checkout finds the committed
    fixture under ``tool_system/fixtures``; a training run writes the
    working copy under ``models/`` and that one wins when it exists.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.get("REBAR_TOOLSET_MODEL", "").strip()
    if env:
        return env
    working = os.path.join(root, "models", "toolset", "toolset.bin")
    if os.path.exists(working):
        return working
    return os.path.join(root, "tool_system", "fixtures", "toolset_model.bin")


def enabled() -> bool:
    """Opt-in switch: ``REBAR_TOOLSET_SELECT=1`` (or on/true/yes)."""
    return os.environ.get("REBAR_TOOLSET_SELECT", "").strip().lower() in (
        "1", "true", "yes", "on")


def from_env() -> Optional["ToolSetSelector"]:
    """The selector when enabled and loadable, else None (never raises)."""
    if not enabled():
        return None
    path = default_model_path()
    if not os.path.exists(path):
        return None
    try:
        return ToolSetSelector(path=path)
    except Exception:
        _fell_back()
        return None
