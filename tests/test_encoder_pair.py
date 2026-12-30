"""A head on another training's encoder is an error, not a wrong answer."""
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from model.rust_encoder import _belongs


def test_weights_and_graph_must_come_from_one_training(tmp_path: Path):
    folder, export = tmp_path / "m", tmp_path / "o"
    folder.mkdir()
    export.mkdir()
    bias = np.random.default_rng(1).normal(size=384).astype(np.float32)
    save_file({"encoder.layer.11.output.LayerNorm.bias": bias}, str(folder / "model.safetensors"))
    (export / "model.onnx").write_bytes(b"graph" + bias.tobytes() + b"end")
    assert _belongs(folder, export)
    (export / "model.onnx").write_bytes(b"graph" + (bias + 1e-3).tobytes() + b"end")
    assert not _belongs(folder, export)
