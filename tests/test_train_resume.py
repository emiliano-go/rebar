"""A training that is cut off goes on from its last save and ends with the same weights."""
import json
import os
import signal
import subprocess
import time

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

from training import rust_fit

pytestmark = pytest.mark.skipif(not rust_fit.BINARY.exists() or not os.path.exists("/dev/nvidia0") or os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                                reason="needs rebar-train and the graphics card: on the CPU dropout cannot be repeated")
STEPS = 10


def test_a_killed_run_ends_like_an_unbroken_one(tmp_path):
    tokens, seed = rust_fit.Tokens(16), np.random.default_rng(1)
    save_file({**rust_fit.base_weights(), **rust_fit.new_head("x", 384, 2, seed)}, tmp_path / "in")
    (tmp_path / "plan").write_text(json.dumps({"weights": [1.0], "divide": 1.0, "clip": 1.0, "encoder_lr": 4e-5, "head_lr": 1e-3, "steps": STEPS, "warm": 0.3}))
    (tmp_path / "batches").write_text("".join(json.dumps([{"kind": "class", "head": "x", "gold": [i % 2, 1], "rows": [
        tokens.row("the kite number %d" % i), tokens.row("where is it")]}]) + "\n" for i in range(STEPS)))

    def run(out, **more):
        return subprocess.Popen([rust_fit.BINARY, "input-train", *(tmp_path / x for x in ("in", "plan", "batches", out))],
                                env={**os.environ, "RAYON_NUM_THREADS": "4", **more}, stdout=subprocess.PIPE, text=True)
    assert run("whole").wait() == 0
    cut = run("cut", REBAR_TRAIN_SAVE="2")
    while not (tmp_path / "cut.part").exists():
        assert cut.poll() is None, "it ended before its first save"
        time.sleep(0.005)
    cut.send_signal(signal.SIGKILL)
    cut.wait()
    assert not (tmp_path / "cut").exists()
    again = run("cut", REBAR_TRAIN_SAVE="2")
    assert "goes on after step" in again.communicate()[0] and again.returncode == 0
    a, b = load_file(tmp_path / "whole"), load_file(tmp_path / "cut")
    assert a.keys() == b.keys() and all(np.allclose(a[k], b[k], atol=1e-6) for k in a)
    assert not (tmp_path / "cut.part").exists()
