"""Unit and end-to-end tests for Personal Handwriting / Custom OCR Self-Trainer."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_SYS = REPO_ROOT / "tool_system"
for p in (str(REPO_ROOT), str(TOOL_SYS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from organ.ocr_self_train import (  # noqa: E402
    add_ocr_training_sample,
    apply_personal_ocr_model,
    fit_personal_ocr_model,
    get_ocr_trainer_status,
    lookup_visual_exemplar,
)
from organ.visual_organ import OcrLine, extract_ocr, load_image_input  # noqa: E402
from api_cq import run_cq_ocr_status, run_cq_ocr_train  # noqa: E402

HAS_MAGICK = bool(shutil.which("magick") or shutil.which("convert"))
HAS_TESSERACT = bool(shutil.which("tesseract"))


def _make_text_png(path: Path, lines: list[str], size: str = "960x320") -> Path:
    magick = shutil.which("magick") or shutil.which("convert")
    assert magick is not None
    cmd = [
        magick,
        "-size", size,
        "xc:white",
        "-fill", "black",
        "-pointsize", "32",
        "-gravity", "NorthWest",
        "-annotate", "+30+40", "\n".join(lines),
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=10)
    return path


class TestOcrSelfTrainUnit(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.data_root = Path(self.tmp_dir.name) / "tool_data"
        self._orig_env = os.environ.get("REBAR_DATA_ROOT")
        os.environ["REBAR_DATA_ROOT"] = str(self.data_root)

    def tearDown(self):
        if self._orig_env is None:
            os.environ.pop("REBAR_DATA_ROOT", None)
        else:
            os.environ["REBAR_DATA_ROOT"] = self._orig_env
        self.tmp_dir.cleanup()

    def test_fit_and_apply_personal_ocr_model_and_preserve_clean_text(self):
        samples = [
            {
                "ocr_raw": "The algoritbm computes the derivafive of f(x)",
                "corrected_text": "The algorithm computes the derivative of f(x)",
            },
            {
                "ocr_raw": "This algoritbm uses a fast rnethod for derivafive",
                "corrected_text": "This algorithm uses a fast method for derivative",
            },
            {
                "ocr_raw": "Apply the rnethod to find the derivafive",
                "corrected_text": "Apply the method to find the derivative",
            },
        ]
        model = fit_personal_ocr_model(samples, user="alice")
        self.assertIn("algoritbm", model["word_rules"])
        self.assertEqual(model["word_rules"]["algoritbm"]["target"], "algorithm")
        self.assertIn("derivafive", model["word_rules"])
        self.assertEqual(model["word_rules"]["derivafive"]["target"], "derivative")
        self.assertIn("rnethod", model["word_rules"])
        self.assertEqual(model["word_rules"]["rnethod"]["target"], "method")
        self.assertGreater(len(model["char_rules"]), 0)
        self.assertIn("algorithm", model["lexicon"])

        # Persist via add_ocr_training_sample using precomputed ocr_raw (no image needed)
        for s in samples:
            add_ocr_training_sample(
                "synthetic.png",
                corrected_text=s["corrected_text"],
                user="alice",
                tags=["calculus", "cs"],
                ocr_raw=s["ocr_raw"],
                compute_embedding=False,
            )

        status = get_ocr_trainer_status(user="alice")
        self.assertTrue(status["ready"])
        self.assertEqual(status["samples"], 3)
        self.assertGreaterEqual(status["learned_word_rules"], 3)
        self.assertGreaterEqual(status["learned_char_rules"], 2)

        # Apply to unseen noisy lines
        noisy_lines = [
            OcrLine(1, "Algoritbm for the derivafive using rnethod", 72.0, (0, 0, 400, 30), 6),
            OcrLine(2, "Clean printed text remains completely untouched.", 96.0, (0, 40, 400, 30), 6),
        ]
        fixed = apply_personal_ocr_model(noisy_lines, user="alice")
        self.assertEqual(fixed[0].text, "Algorithm for the derivative using method")
        self.assertEqual(fixed[1].text, "Clean printed text remains completely untouched.")

        # Untrained user is unaffected
        untouched = apply_personal_ocr_model(noisy_lines, user="bob")
        self.assertEqual(untouched[0].text, noisy_lines[0].text)

    @unittest.skipUnless(HAS_MAGICK and HAS_TESSERACT, "requires ImageMagick and Tesseract")
    def test_end_to_end_unseen_image_auto_corrected_after_training(self):
        img_dir = Path(self.tmp_dir.name) / "imgs"
        img_dir.mkdir(parents=True, exist_ok=True)

        # 3 labeled "handwritten" training pages with consistent OCR confusions
        train_pairs = [
            (
                ["Lecture 1: algoritbm complexity", "Compute the derivafive step by step"],
                "Lecture 1: algorithm complexity\nCompute the derivative step by step",
            ),
            (
                ["Lecture 2: greedy algoritbm", "Take the partial derivafive today"],
                "Lecture 2: greedy algorithm\nTake the partial derivative today",
            ),
            (
                ["Lecture 3: sorting algoritbm", "Verify the second derivafive"],
                "Lecture 3: sorting algorithm\nVerify the second derivative",
            ),
        ]

        for idx, (noisy_lines, corrected) in enumerate(train_pairs, 1):
            p = _make_text_png(img_dir / f"train_{idx}.png", noisy_lines)
            res = add_ocr_training_sample(
                str(p),
                corrected_text=corrected,
                user="student1",
                tags=["college_notes"],
            )
            self.assertEqual(res["samples"], idx)

        # Verify persistence files exist
        personal_dir = self.data_root / "users" / "student1" / "ocr_personal"
        self.assertTrue((personal_dir / "samples.jsonl").is_file())
        self.assertTrue((personal_dir / "model.json").is_file())

        # New unseen image with the same handwriting errors
        unseen = _make_text_png(
            img_dir / "unseen_exam.png",
            ["Final review: algoritbm and derivafive"],
        )
        img_payload = load_image_input(str(unseen))

        # Raw OCR without personal model still has the errors
        raw_ocr = extract_ocr(img_payload, user="student1", apply_personal=False)
        self.assertIn("algoritbm", raw_ocr.full_text.lower())
        self.assertIn("derivafive", raw_ocr.full_text.lower())

        # Standard extract_ocr automatically applies the user's personal OCR model!
        adapted_ocr = extract_ocr(img_payload, user="student1")
        self.assertIn("algorithm", adapted_ocr.full_text.lower())
        self.assertIn("derivative", adapted_ocr.full_text.lower())
        self.assertNotIn("algoritbm", adapted_ocr.full_text.lower())
        self.assertNotIn("derivafive", adapted_ocr.full_text.lower())

        # Visual exemplar lookup finds a recurring template
        ex = lookup_visual_exemplar(str(img_dir / "train_1.png"), user="student1", min_similarity=0.80)
        self.assertIsNotNone(ex)
        self.assertGreaterEqual(ex["similarity"], 0.80)

    @unittest.skipUnless(HAS_MAGICK and HAS_TESSERACT, "requires ImageMagick and Tesseract")
    def test_http_cq_ocr_train_and_status_handlers(self):
        img_dir = Path(self.tmp_dir.name) / "http_imgs"
        img_dir.mkdir(parents=True, exist_ok=True)
        p = _make_text_png(img_dir / "note.png", ["The algoritbm is fast"])

        code, err = run_cq_ocr_train({"image": str(p)})
        self.assertEqual(code, 400)
        self.assertIn("error", err)

        code, body = run_cq_ocr_train({
            "image": str(p),
            "corrected_text": "The algorithm is fast",
            "user": "http_user",
            "tags": ["cs101"],
        })
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["samples"], 1)
        self.assertGreaterEqual(body["learned_word_rules"], 1)

        code, st = run_cq_ocr_status(user="http_user")
        self.assertEqual(code, 200)
        self.assertTrue(st["ok"])
        self.assertTrue(st["ready"])
        self.assertEqual(st["samples"], 1)


if __name__ == "__main__":
    unittest.main()
