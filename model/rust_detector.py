"""ONNX object detectors on the Rust encoder library (encoder-rs/src/detect.rs)."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from model import rust_encoder

_I64 = ctypes.POINTER(ctypes.c_int64)
_F32 = ctypes.POINTER(ctypes.c_float)


class Session:
    """One exported detector. run() returns (logits, boxes) as flat float32 arrays."""

    def __init__(self, model: Path) -> None:
        self.lib = rust_encoder._library()
        self.lib.rb_load_detector.restype = ctypes.c_void_p
        self.lib.rb_load_detector.argtypes = [ctypes.c_char_p]
        self.lib.rb_free_detector.argtypes = [ctypes.c_void_p]
        self.lib.rb_detect.restype = ctypes.c_int
        self.lib.rb_detect.argtypes = [ctypes.c_void_p, _F32, ctypes.c_size_t, _I64, _I64,
                                       ctypes.c_size_t, ctypes.c_size_t, _F32, ctypes.c_size_t,
                                       _F32, ctypes.c_size_t]
        self.handle = self.lib.rb_load_detector(str(model).encode())
        if not self.handle:
            raise rust_encoder.QAError("not_cached", f"cannot load the ONNX detector {model}")

    def __del__(self) -> None:
        handle, self.handle = getattr(self, "handle", None), None
        if handle:
            self.lib.rb_free_detector(handle)

    def run(self, pixels: np.ndarray, logits: int, boxes: int, ids: np.ndarray | None = None,
            mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """pixels [3, side, side]; ids and mask [queries, tokens] for an open detector."""
        pixels = np.ascontiguousarray(pixels, np.float32)
        out_logits, out_boxes = np.empty(logits, np.float32), np.empty(boxes, np.float32)
        queries, tokens = (0, 0) if ids is None else ids.shape
        if ids is not None:
            ids = np.ascontiguousarray(ids, np.int64)
            mask = np.ascontiguousarray(mask, np.int64)
        code = self.lib.rb_detect(
            self.handle, pixels.ctypes.data_as(_F32), pixels.shape[-1],
            None if ids is None else ids.ctypes.data_as(_I64),
            None if mask is None else mask.ctypes.data_as(_I64), queries, tokens,
            out_logits.ctypes.data_as(_F32), logits, out_boxes.ctypes.data_as(_F32), boxes)
        if code:
            raise rust_encoder.QAError("forward_failed", "the detector failed (see stderr)")
        return out_logits, out_boxes
