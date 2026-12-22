"""Smoke test for the pure-Rust SigLIP 2 vision encoder."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RBCQ = ROOT / "models" / "vision_cq" / "siglip2_vision_cq3_qat.rbcq"
SO = ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so"


@unittest.skipUnless(RBCQ.is_file() and SO.is_file(), "vision CQ artifacts not built")
class VisionCqTest(unittest.TestCase):
    def test_zero_image_embedding_without_torch(self):
        code = r"""
import sys
import numpy as np
from organ.vision_cq_runtime import encode_pixels
vec = encode_pixels(np.zeros((1, 3, 224, 224), dtype=np.float32))
assert vec is not None and len(vec) == 768
assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
print("TORCH=%s" % ("torch" in sys.modules))
print("DIM=%d" % len(vec))
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["REBAR_TOTEM"] = "0"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        self.assertIn("TORCH=False", proc.stdout)
        self.assertIn("DIM=768", proc.stdout)


if __name__ == "__main__":
    unittest.main()
