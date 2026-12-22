"""End-to-end smoke for the zero-PyTorch pointer-copy path.

Skipped when the exported CQ artifacts or the built decoder library are absent.
The subprocess is intentional: it proves that `REBAR_GEN_HEAD_BACKEND=rust`
can generate without importing torch in a fresh interpreter.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RBCQ = ROOT / "models" / "pointer_copy_gen_head" / "pointer_copy_head_v2_cq3.rbcq"
SO = ROOT / "decoder-rs" / "target" / "release" / "librebar_decoder.so"
TOKENIZER = ROOT / ".cache" / "modernbert-base" / "tokenizer.json"
ENCODER = ROOT / "models" / "modernbert_4head" / "modernbert_4head_cq3.rbcq"


@unittest.skipUnless(
    RBCQ.is_file() and SO.is_file() and TOKENIZER.is_file() and ENCODER.is_file(),
    "pointer-copy Rust artifacts not built",
)
class RustPointerCopyTest(unittest.TestCase):
    def test_rust_generation_does_not_import_torch(self):
        code = r"""
import sys
from organ.pointer_copy_runtime import _RUNTIME
assert _RUNTIME.ensure_loaded()
out = _RUNTIME.realize(
    "Explain in simple terms what the Q3 budget is?",
    "$4,200",
    "The approved Q3 budget is $4,200 for infrastructure.",
    task="ELI5",
    max_new_tokens=32,
)
print("BACKEND=%s" % _RUNTIME._backend)
print("TORCH=%s" % ("torch" in sys.modules))
print("OUT=%r" % out)
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        env["REBAR_TOTEM"] = "0"
        env["REBAR_GEN_HEAD_BACKEND"] = "rust"
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
        self.assertIn("BACKEND=rust_cq", proc.stdout)
        self.assertIn("TORCH=False", proc.stdout)
        self.assertIn("$4,200", proc.stdout)


if __name__ == "__main__":
    unittest.main()
