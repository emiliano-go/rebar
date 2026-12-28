"""DeBERTa-v2 sequence classifier on the Rust encoder (encoder-rs/src/deberta.rs), f32, no torch."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from model.rust_encoder import LIBRARY

_U32 = ctypes.POINTER(ctypes.c_uint32)
_F32 = ctypes.POINTER(ctypes.c_float)
_lib: list = []


def _library():
    if not _lib:
        lib = ctypes.CDLL(str(LIBRARY))  # a missing library is an error, not a fallback
        lib.rb_deb_load.restype = ctypes.c_void_p
        lib.rb_deb_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.rb_deb_free.argtypes = [ctypes.c_void_p]
        lib.rb_deb_logits.argtypes = [ctypes.c_void_p, _U32, ctypes.c_size_t, _F32]
        lib.rb_deb_trace.argtypes = [ctypes.c_void_p, _U32, ctypes.c_size_t, ctypes.c_size_t, _F32]
        _lib.append(lib)
    return _lib[0]


class DebertaClassifier:
    """Class logits for a (first, second) text pair. `folder` is a models_rust_new export."""

    def __init__(self, folder: Path, max_length: int = 192) -> None:
        self.lib = _library()
        folder = Path(folder)
        self.handle = self.lib.rb_deb_load(str(folder / "model.safetensors").encode(),
                                           str(folder / "config.json").encode())
        if not self.handle:
            raise RuntimeError(f"cannot load the DeBERTa export in {folder}")
        config = json.loads((folder / "config.json").read_text())
        self.labels = [str(config["id2label"][str(i)]).lower() for i in range(len(config["id2label"]))]
        self.hidden = int(config["hidden_size"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length, strategy="longest_first")

    def encode(self, first: str, second: str):
        return self.tokenizer.encode(first, second)

    def logits(self, first: str, second: str) -> np.ndarray:
        enc = self.encode(first, second)
        ids = np.asarray(enc.ids, np.uint32)
        out = np.empty(len(self.labels), np.float32)
        if self.lib.rb_deb_logits(self.handle, ids.ctypes.data_as(_U32), len(ids),
                                  out.ctypes.data_as(_F32)):
            raise RuntimeError("the DeBERTa forward failed")
        return out

    def trace(self, first: str, second: str, layer: int) -> np.ndarray:
        """Hidden states after `layer` (0 = embeddings), [tokens, hidden]."""
        enc = self.encode(first, second)
        ids = np.asarray(enc.ids, np.uint32)
        n = len(ids)
        out = np.empty((n, self.hidden), np.float32)
        if self.lib.rb_deb_trace(self.handle, ids.ctypes.data_as(_U32), n, layer,
                                 out.ctypes.data_as(_F32)):
            raise RuntimeError("the DeBERTa trace failed")
        return out

    def __del__(self) -> None:
        handle = getattr(self, "handle", None)
        if handle:
            self.lib.rb_deb_free(handle)
            self.handle = None
