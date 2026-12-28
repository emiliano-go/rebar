"""A SigLIP or CLIP image and text tower on the Rust encoder (encoder-rs `rb_load_tower`).

A tower folder is what scripts/export_vision_tower.py writes: image.onnx, text.onnx,
tokenizer.json and meta.json. Features come back unit length.
"""
from __future__ import annotations

import ctypes
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from model import rust_encoder

_I64 = ctypes.POINTER(ctypes.c_int64)
_F32 = ctypes.POINTER(ctypes.c_float)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


class Tower:
    def __init__(self, folder: Path) -> None:
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.backend = str(meta["backend"])
        self.dim = int(meta["dim"])
        self.logit_scale = float(meta["logit_scale"])
        self.logit_bias = float(meta["logit_bias"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(int(meta["max_length"]))
        length = int(meta["max_length"]) if meta["padding"] == "max_length" else None
        self.tokenizer.enable_padding(length=length, pad_id=int(meta["pad_id"]),
                                      pad_token=meta["pad_token"])
        self.lib = lib = rust_encoder._library()
        lib.rb_load_tower.restype = ctypes.c_void_p
        lib.rb_load_tower.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.rb_free_tower.argtypes = [ctypes.c_void_p]
        lib.rb_tower_image.restype = ctypes.c_int
        lib.rb_tower_image.argtypes = [ctypes.c_void_p, _F32, ctypes.c_size_t, ctypes.c_size_t,
                                       ctypes.c_size_t, _F32]
        lib.rb_tower_text.restype = ctypes.c_int
        lib.rb_tower_text.argtypes = [ctypes.c_void_p, _I64, _I64, ctypes.c_size_t,
                                      ctypes.c_size_t, _F32]
        self._handles = []
        self._image = self._load(folder / "image.onnx")
        self._text = self._load(folder / "text.onnx")

    def _load(self, model: Path) -> int:
        handle = self.lib.rb_load_tower(str(model).encode(), self.dim)
        if not handle:
            raise rust_encoder.QAError("not_cached", f"cannot load the vision tower {model}")
        self._handles.append(handle)
        return handle

    def __del__(self) -> None:
        for handle in getattr(self, "_handles", []):
            self.lib.rb_free_tower(handle)
        self._handles = []

    def image(self, pixels: np.ndarray) -> np.ndarray:
        """[rows, 3, H, W] normalised pixels to [rows, dim]."""
        pixels = np.ascontiguousarray(pixels, np.float32)
        rows, _, h, w = pixels.shape
        out = np.empty((rows, self.dim), np.float32)
        if self.lib.rb_tower_image(self._image, pixels.ctypes.data_as(_F32), rows, h, w,
                                   out.ctypes.data_as(_F32)):
            raise rust_encoder.QAError("forward_failed", "the image tower failed (see stderr)")
        return _unit(out)

    def text(self, prompts: Sequence[str], batch: int = 64) -> np.ndarray:
        """[len(prompts), dim]."""
        out = np.empty((len(prompts), self.dim), np.float32)
        for start in range(0, len(prompts), batch):
            encoded = self.tokenizer.encode_batch(list(prompts[start:start + batch]))
            ids = np.asarray([e.ids for e in encoded], np.int64)
            mask = np.asarray([e.attention_mask for e in encoded], np.int64)
            part = out[start:start + len(encoded)]
            if self.lib.rb_tower_text(self._text, ids.ctypes.data_as(_I64),
                                      mask.ctypes.data_as(_I64), *ids.shape,
                                      part.ctypes.data_as(_F32)):
                raise rust_encoder.QAError("forward_failed", "the text tower failed (see stderr)")
        return _unit(out)
