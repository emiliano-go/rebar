"""Rust-backed ``CallGrammar`` fast path.

The Python FSM in :mod:`model.pointer_copy_gen_head` walks all 50k vocabulary
pieces character by character for every decode step. This module keeps the
same public API (``advance``/``get_blocked_mask``/``allowed_token_ids``/
``is_complete``/``phase_name``) but the per-token walk and mask fill happen in
``decoder-rs`` (``call_grammar.rs`` + ``abi_grammar.rs``).

The Rust handle is built once per request from a :class:`CallGrammarSpec`.
Enum/bool literal sets and value kinds are still computed here by the Python
reference helpers, so schema semantics have a single owner.

Select it with ``REBAR_GRAMMAR_BACKEND=rust`` (or ``auto``, the default in
:func:`model.schema_call_decoder.build_call_grammar`, which uses Rust when the
shared library is loadable and falls back to Python otherwise). Set
``REBAR_GRAMMAR_BACKEND=python`` to force the reference implementation.
"""
from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path

import numpy as np

from model.pointer_copy_gen_head import (
    CallGrammar,
    param_literal_set,
    param_value_kind,
)

_KIND_TO_U8 = {"any": 0, "literal": 1, "number": 2, "string": 3}

_LIB_LOCK = threading.Lock()
_LIB = None
_LIB_FAILED = False

# (pieces_ref, blob, offsets, blob_array, offsets_array), keyed by id(pieces).
# The tuple holds a strong reference to the pieces list, so its id cannot be
# reused while the entry exists.
_PIECE_CACHE: dict[int, tuple] = {}
_PIECE_CACHE_MAX = 8


def _lib_candidates() -> list[Path]:
    root = Path(__file__).resolve().parents[1]
    names = ("librebar_decoder.so", "librebar_decoder.dylib", "rebar_decoder.dll")
    out: list[Path] = []
    env = os.environ.get("REBAR_DECODER_LIB", "").strip()
    if env:
        out.append(Path(env))
    for sub in ("release", "debug"):
        for name in names:
            out.append(root / "decoder-rs" / "target" / sub / name)
    return out


def _bind(lib: ctypes.CDLL) -> None:
    u8p = ctypes.POINTER(ctypes.c_uint8)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    lib.rb_grammar_new.argtypes = [
        u8p, ctypes.c_size_t, u32p, ctypes.c_size_t,
        u8p, ctypes.c_size_t, ctypes.c_int64,
    ]
    lib.rb_grammar_new.restype = ctypes.c_void_p
    lib.rb_grammar_free.argtypes = [ctypes.c_void_p]
    lib.rb_grammar_free.restype = None
    lib.rb_grammar_reset.argtypes = [ctypes.c_void_p]
    lib.rb_grammar_reset.restype = ctypes.c_int32
    lib.rb_grammar_blocked_mask.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, u8p, ctypes.c_size_t,
    ]
    lib.rb_grammar_blocked_mask.restype = ctypes.c_int32
    lib.rb_grammar_advance.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.rb_grammar_advance.restype = ctypes.c_int32
    lib.rb_grammar_complete.argtypes = [ctypes.c_void_p]
    lib.rb_grammar_complete.restype = ctypes.c_int32
    lib.rb_grammar_phase.argtypes = [ctypes.c_void_p]
    lib.rb_grammar_phase.restype = ctypes.c_uint32
    lib.rb_grammar_vocab.argtypes = [ctypes.c_void_p]
    lib.rb_grammar_vocab.restype = ctypes.c_uint32


def _load_lib():
    """Return the loaded decoder library, or None when it is not available."""
    global _LIB, _LIB_FAILED
    if _LIB is not None:
        return _LIB
    if _LIB_FAILED:
        return None
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        if _LIB_FAILED:
            return None
        for path in _lib_candidates():
            if not path.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(path))
                _bind(lib)
            except (OSError, AttributeError):
                continue
            _LIB = lib
            return _LIB
        _LIB_FAILED = True
        return None


def rust_grammar_available() -> bool:
    """True when the shared library exports the call-grammar C ABI."""
    return _load_lib() is not None


def _u32(value: int) -> bytes:
    return int(value).to_bytes(4, "little")


def _put_str(out: bytearray, text: str) -> None:
    raw = str(text).encode("utf-8")
    out += _u32(len(raw))
    out += raw


def encode_grammar_spec(spec) -> bytes:
    """Serialize a ``CallGrammarSpec`` into the Rust ``CG1`` blob."""
    out = bytearray(b"CG1\0")
    out += _u32(1)
    flags = (1 if spec.allow_none else 0) | (2 if spec.allow_exact_names else 0)
    out += _u32(flags)
    tools = list(spec.tools or ())
    out += _u32(len(tools))
    for tool in tools:
        _put_str(out, tool.name)
        params = list(tool.params or ())
        out += _u32(len(params))
        for param in params:
            _put_str(out, param.name)
            out.append(_KIND_TO_U8[param_value_kind(param)])
            out.append(1 if param.required else 0)
            literals = sorted(param_literal_set(param))
            out += _u32(len(literals))
            for literal in literals:
                _put_str(out, literal)
    _put_str(out, spec.query_text or "")
    return bytes(out)


def _piece_table(pieces):
    """UTF-8 blob + offsets + reusable ctypes arrays for one vocabulary."""
    key = id(pieces)
    hit = _PIECE_CACHE.get(key)
    if hit is not None and hit[0] is pieces:
        return hit[1], hit[2], hit[3], hit[4]
    blob = bytearray()
    offsets = [0]
    for piece in pieces:
        blob += str(piece).encode("utf-8")
        offsets.append(len(blob))
    blob = bytes(blob)
    blob_arr = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
    offsets_arr = (ctypes.c_uint32 * len(offsets))(*offsets)
    if len(_PIECE_CACHE) >= _PIECE_CACHE_MAX:
        _PIECE_CACHE.clear()
    _PIECE_CACHE[key] = (pieces, blob, offsets, blob_arr, offsets_arr)
    return blob, offsets, blob_arr, offsets_arr


class RustCallGrammar:
    """Drop-in replacement for the Python ``CallGrammar`` backed by Rust."""

    PHASES = CallGrammar.PHASES

    def __init__(self, spec) -> None:
        lib = _load_lib()
        if lib is None:
            raise RuntimeError(
                "librebar_decoder.so with the call-grammar ABI was not found; "
                "build with `cd decoder-rs && cargo build --release --lib`")
        self.spec = spec
        self.pieces = spec.pieces
        self._lib = lib
        _blob, _offsets, blob_arr, offsets_arr = _piece_table(self.pieces)
        spec_bytes = encode_grammar_spec(spec)
        spec_arr = (ctypes.c_uint8 * len(spec_bytes)).from_buffer_copy(spec_bytes)
        eos = -1 if spec.eos_token_id is None else int(spec.eos_token_id)
        self._handle = lib.rb_grammar_new(
            blob_arr, len(_blob), offsets_arr, len(self.pieces),
            spec_arr, len(spec_bytes), eos)
        if not self._handle:
            raise RuntimeError("rb_grammar_new rejected the vocabulary/spec")
        self._vocab = int(lib.rb_grammar_vocab(self._handle))
        self._buf = (ctypes.c_uint8 * self._vocab)()
        self._np_buf = np.frombuffer(self._buf, dtype=np.uint8)

    # -- lifecycle ----------------------------------------------------------
    def __del__(self):
        handle = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if handle and lib is not None:
            try:
                lib.rb_grammar_free(handle)
            except Exception:
                pass
            self._handle = None

    # -- public API ---------------------------------------------------------
    def reset(self) -> None:
        self._lib.rb_grammar_reset(self._handle)

    def is_complete(self) -> bool:
        return bool(self._lib.rb_grammar_complete(self._handle))

    @property
    def phase_name(self) -> str:
        return self.PHASES[int(self._lib.rb_grammar_phase(self._handle))]

    def advance(self, token_id: int) -> None:
        self._lib.rb_grammar_advance(self._handle, int(token_id) & 0xFFFFFFFF)

    def _fill_mask(self, eos_token_id) -> None:
        eos = self.spec.eos_token_id if eos_token_id is None else eos_token_id
        eos_i64 = -1 if eos is None else int(eos)
        rc = self._lib.rb_grammar_blocked_mask(
            self._handle, eos_i64, self._buf, self._vocab)
        if rc != 0:
            raise RuntimeError(f"rb_grammar_blocked_mask failed rc={rc}")

    def get_blocked_mask(self, device=None, eos_token_id=None):
        """Bool tensor [V]; True marks a token the grammar blocks."""
        import torch

        self._fill_mask(eos_token_id)
        blocked = torch.from_numpy(self._np_buf.astype(np.bool_))
        if device is not None:
            blocked = blocked.to(device=device)
        return blocked

    def allowed_token_ids(self, eos_token_id=None) -> list[int]:
        self._fill_mask(eos_token_id)
        return np.flatnonzero(self._np_buf == 0).tolist()
