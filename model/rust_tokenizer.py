"""Compact mmap-backed tokenizer wrapper (drop-in for the HF runtime surface used here).

Runtime tokenizer JSON is precompiled once into a `.rtok` with the same normalizer,
pre-tokenizer, post-processor and decoder as the Hugging Face tokenizer, while the BPE /
WordPiece / Unigram vocabulary and merge tables live in a memory-mapped binary file.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import threading
from array import array
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LIB_ENV = "REBAR_TOKENIZER_LIB"
_COMPILER_ENV = "REBAR_TOKENIZER_COMPILER"
_CACHE_ENV = "REBAR_TOKENIZER_CACHE"
_LIB_CANDIDATES = (
    _REPO_ROOT / "tokenizer-rs" / "target" / "release" / "librebar_tokenizer.so",
    _REPO_ROOT / "tokenizer-rs" / "target" / "debug" / "librebar_tokenizer.so",
)
_COMPILER_CANDIDATES = (
    _REPO_ROOT / "tokenizer-rs" / "target" / "release" / "rtok_compile",
    _REPO_ROOT / "tokenizer-rs" / "target" / "debug" / "rtok_compile",
)

_LIB = None
_LIB_LOCK = threading.Lock()


class _TokResult(ctypes.Structure):
    _fields_ = [
        ("ids", ctypes.POINTER(ctypes.c_uint32)),
        ("types", ctypes.POINTER(ctypes.c_uint32)),
        ("offsets", ctypes.POINTER(ctypes.c_uint32)),
        ("sequence_ids", ctypes.POINTER(ctypes.c_int32)),
        ("word_ids", ctypes.POINTER(ctypes.c_int32)),
        ("len", ctypes.c_size_t),
    ]


class _TokString(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("len", ctypes.c_size_t)]


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        explicit = os.environ.get(_LIB_ENV)
        candidates = [Path(explicit)] if explicit else list(_LIB_CANDIDATES)
        lib_path = next((p for p in candidates if p.is_file()), None)
        if lib_path is None:
            raise RuntimeError(
                "compact tokenizer library not built; run "
                "`cargo build --release --offline` in tokenizer-rs"
            )
        lib = ctypes.CDLL(str(lib_path))
        lib.rb_tok_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.rb_tok_load.restype = ctypes.c_void_p
        lib.rb_tok_free.argtypes = [ctypes.c_void_p]
        lib.rb_tok_free.restype = None
        lib.rb_tok_set_truncation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
        lib.rb_tok_set_truncation.restype = ctypes.c_int
        lib.rb_tok_set_padding_none.argtypes = [ctypes.c_void_p]
        lib.rb_tok_set_padding_none.restype = ctypes.c_int
        lib.rb_tok_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint8,
            ctypes.POINTER(_TokResult), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.rb_tok_encode.restype = ctypes.c_int
        lib.rb_tok_encode_pretokenized.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_char_p), ctypes.c_size_t, ctypes.c_uint8,
            ctypes.c_uint8, ctypes.POINTER(_TokResult), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.rb_tok_encode_pretokenized.restype = ctypes.c_int
        lib.rb_tok_free_result.argtypes = [ctypes.POINTER(_TokResult)]
        lib.rb_tok_free_result.restype = None
        lib.rb_tok_token_to_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.rb_tok_token_to_id.restype = ctypes.c_int64
        lib.rb_tok_vocab_size.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        lib.rb_tok_vocab_size.restype = ctypes.c_size_t
        lib.rb_tok_decode.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
            ctypes.c_uint8, ctypes.POINTER(_TokString), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.rb_tok_decode.restype = ctypes.c_int
        lib.rb_tok_free_string.argtypes = [ctypes.POINTER(_TokString)]
        lib.rb_tok_free_string.restype = None
        _LIB = lib
        return lib


class RustEncoding:
    __slots__ = (
        "ids", "type_ids", "offsets",
        "_seq_bytes", "_word_bytes", "_sequence_ids_cache", "_word_ids_cache",
    )

    def __init__(self, ids, type_ids, offsets, seq_bytes, word_bytes) -> None:
        self.ids = ids
        self.type_ids = type_ids
        self.offsets = offsets
        self._seq_bytes = seq_bytes
        self._word_bytes = word_bytes
        self._sequence_ids_cache = None
        self._word_ids_cache = None

    @staticmethod
    def _decode_optional(raw: bytes):
        if not raw:
            return []
        a = array("i")
        a.frombytes(raw)
        return [v if v >= 0 else None for v in a]

    @property
    def sequence_ids(self):
        if self._sequence_ids_cache is None:
            self._sequence_ids_cache = self._decode_optional(self._seq_bytes)
        return self._sequence_ids_cache

    @property
    def word_ids(self):
        if self._word_ids_cache is None:
            self._word_ids_cache = self._decode_optional(self._word_bytes)
        return self._word_ids_cache


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_ok(path: Path, sha: bytes) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
    except OSError:
        return False
    if len(head) < 64 or head[:8] != b"RTOK1\0\0\0":
        return False
    if int.from_bytes(head[8:12], "little") != 1:
        return False
    return head[32:64] == sha


def _artifact_path(src: Path, sha_hex: str) -> Path:
    explicit = os.environ.get(_CACHE_ENV)
    if explicit:
        base = Path(explicit)
    else:
        base = src.parent
        try:
            base.mkdir(parents=True, exist_ok=True)
            if not os.access(base, os.W_OK):
                raise PermissionError
        except OSError:
            base = Path.home() / ".cache" / "rebar" / "tokenizers"
            base.mkdir(parents=True, exist_ok=True)
    if explicit:
        base.mkdir(parents=True, exist_ok=True)
        return base / f"{src.parent.name}-{sha_hex[:16]}.rtok"
    return base / "tokenizer.rtok"


def _compiler() -> Path:
    explicit = os.environ.get(_COMPILER_ENV)
    candidates = [Path(explicit)] if explicit else list(_COMPILER_CANDIDATES)
    for p in candidates:
        if p.is_file():
            return p
    raise RuntimeError(
        "compact tokenizer compiler not built; run "
        "`cargo build --release --offline` in tokenizer-rs"
    )


def _ensure_artifact(src: Path, sha_hex: str) -> Path:
    sha = bytes.fromhex(sha_hex)
    target = _artifact_path(src, sha_hex)
    if _artifact_ok(target, sha):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.build-{os.getpid()}")
    try:
        proc = subprocess.run(
            [str(_compiler()), str(src), str(tmp), sha_hex],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"failed to compile compact tokenizer {src}: {proc.stderr.strip()}"
            )
        os.replace(tmp, target)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    if not _artifact_ok(target, sha):
        raise RuntimeError(f"compiled tokenizer artifact is invalid: {target}")
    return target


def _cstr_array(words: Sequence[str]):
    encoded = [w.encode("utf-8") for w in words]
    arr = (ctypes.c_char_p * max(1, len(encoded)))()
    for i, b in enumerate(encoded):
        arr[i] = b
    return arr, encoded


class CompactTokenizer:
    """Thread-safe compact tokenizer with the HF `Tokenizer` methods used by Rebar."""

    def __init__(self, artifact: Path, sha_hex: str) -> None:
        self._lib = _lib()
        err = ctypes.create_string_buffer(512)
        handle = self._lib.rb_tok_load(
            str(artifact).encode(), sha_hex.encode(), err, len(err)
        )
        if not handle:
            raise RuntimeError(f"cannot load compact tokenizer {artifact}: {err.value.decode(errors='replace')}")
        self._handle = ctypes.c_void_p(handle)
        self.artifact = artifact
        self._truncation: Optional[Tuple[int, int]] = None

    @classmethod
    def from_file(cls, path: str | Path) -> "CompactTokenizer":
        src = Path(path).resolve()
        sha_hex = _sha256_file(src)
        artifact = _ensure_artifact(src, sha_hex)
        return cls(artifact, sha_hex)

    def close(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle:
            self._lib.rb_tok_free(handle)
            self._handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def no_padding(self) -> None:
        rc = self._lib.rb_tok_set_padding_none(self._handle)
        if rc != 0:
            raise RuntimeError(f"tokenizer no_padding failed rc={rc}")

    def no_truncation(self) -> None:
        rc = self._lib.rb_tok_set_truncation(self._handle, -1, 0)
        if rc != 0:
            raise RuntimeError(f"tokenizer no_truncation failed rc={rc}")
        self._truncation = None

    def enable_truncation(self, max_length: int, strategy: str = "longest_first",
                          stride: int = 0, direction: str = "right") -> None:
        if stride:
            raise NotImplementedError("compact tokenizer does not support stride")
        if direction != "right":
            raise NotImplementedError("compact tokenizer only supports right truncation")
        strategy_id = {
            "longest_first": 0,
            "only_first": 1,
            "only_second": 2,
        }.get(strategy)
        if strategy_id is None:
            raise ValueError(f"unknown truncation strategy {strategy!r}")
        rc = self._lib.rb_tok_set_truncation(self._handle, int(max_length), strategy_id)
        if rc != 0:
            raise RuntimeError(f"tokenizer enable_truncation failed rc={rc}")
        self._truncation = (int(max_length), strategy_id)

    def token_to_id(self, token: str) -> Optional[int]:
        rid = self._lib.rb_tok_token_to_id(self._handle, token.encode("utf-8"))
        return None if rid < 0 else int(rid)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return int(self._lib.rb_tok_vocab_size(self._handle, 1 if with_added_tokens else 0))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        values = [int(i) for i in ids]
        arr = (ctypes.c_uint32 * max(1, len(values)))(*values)
        out = _TokString()
        err = ctypes.create_string_buffer(512)
        rc = self._lib.rb_tok_decode(
            self._handle, arr, len(values), 1 if skip_special_tokens else 0,
            ctypes.byref(out), err, len(err),
        )
        if rc != 0:
            raise RuntimeError(f"tokenizer decode failed: {err.value.decode(errors='replace')}")
        try:
            raw = ctypes.string_at(out.data, int(out.len)) if out.len else b""
            return raw.decode("utf-8")
        finally:
            self._lib.rb_tok_free_string(ctypes.byref(out))

    def _read_result(self, res: _TokResult) -> RustEncoding:
        n = int(res.len)
        try:
            if n:
                ids_arr = array("I")
                ids_arr.frombytes(ctypes.string_at(res.ids, n * 4))
                ids = ids_arr.tolist()
                types_arr = array("I")
                types_arr.frombytes(ctypes.string_at(res.types, n * 4))
                types = types_arr.tolist()
                off_arr = array("I")
                off_arr.frombytes(ctypes.string_at(res.offsets, n * 8))
                offsets = list(zip(off_arr[0::2], off_arr[1::2]))
                seq_bytes = ctypes.string_at(res.sequence_ids, n * 4)
                word_bytes = ctypes.string_at(res.word_ids, n * 4)
            else:
                ids, types, offsets, seq_bytes, word_bytes = [], [], [], b"", b""
        finally:
            self._lib.rb_tok_free_result(ctypes.byref(res))
        return RustEncoding(ids, types, offsets, seq_bytes, word_bytes)

    def _encode_text(self, text: str, text_pair: Optional[str], add_special_tokens: bool,
                     is_pretokenized: bool) -> RustEncoding:
        if is_pretokenized:
            first = list(text) if isinstance(text, (list, tuple)) else [text]
            if text_pair is None:
                arr, keep = _cstr_array(first)
                res = _TokResult()
                err = ctypes.create_string_buffer(512)
                rc = self._lib.rb_tok_encode_pretokenized(
                    self._handle, arr, len(first), None, 0, 0,
                    1 if add_special_tokens else 0, ctypes.byref(res), err, len(err),
                )
                if rc != 0:
                    raise RuntimeError(f"tokenizer encode failed rc={rc}: {err.value.decode(errors='replace')}")
                return self._read_result(res)
            second = list(text_pair) if isinstance(text_pair, (list, tuple)) else [text_pair]
            arr1, keep1 = _cstr_array(first)
            arr2, keep2 = _cstr_array(second)
            res = _TokResult()
            err = ctypes.create_string_buffer(512)
            rc = self._lib.rb_tok_encode_pretokenized(
                self._handle, arr1, len(first), arr2, len(second), 1,
                1 if add_special_tokens else 0, ctypes.byref(res), err, len(err),
            )
            if rc != 0:
                raise RuntimeError(f"tokenizer encode failed rc={rc}: {err.value.decode(errors='replace')}")
            return self._read_result(res)

        res = _TokResult()
        err = ctypes.create_string_buffer(512)
        pair = None if text_pair is None else text_pair.encode("utf-8")
        rc = self._lib.rb_tok_encode(
            self._handle, text.encode("utf-8"), pair,
            1 if add_special_tokens else 0, ctypes.byref(res), err, len(err),
        )
        if rc != 0:
            raise RuntimeError(f"tokenizer encode failed rc={rc}: {err.value.decode(errors='replace')}")
        return self._read_result(res)

    def encode(self, text, text_pair=None, add_special_tokens: bool = True,
               is_pretokenized: bool = False) -> RustEncoding:
        return self._encode_text(text, text_pair, add_special_tokens, is_pretokenized)

    def encode_batch(self, texts: Iterable, add_special_tokens: bool = True,
                     is_pretokenized: bool = False) -> List[RustEncoding]:
        return [self._encode_text(t, None, add_special_tokens, is_pretokenized) for t in texts]
