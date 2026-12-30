"""Unit and HTTP integration tests for `organ/visual_organ.py` and vision wiring."""
from __future__ import annotations

import base64
import http.client
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_SYS = REPO_ROOT / "tool_system"
for p in (str(REPO_ROOT), str(TOOL_SYS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from organ.visual_organ import (  # noqa: E402
    ClassificationResult,
    OcrLine,
    OcrResult,
    _CONCEPT_BANK,
    _build_visual_action_chips,
    _contextual_ocr_correct,
    _group_ocr_rows,
    analyze_image,
    answer_visual_question,
    compute_visual_embedding,
    cosine_similarity,
    describe_spatial_regions,
    describe_visual_concepts,
    extract_ocr,
    handle_visual_chat_turn,
    load_image_input,
    lookup_visual_concepts,
    visual_organ_status,
)
from api_text import extract_user_images  # noqa: E402

SCREENSHOT_DIR = Path("/home/eclipse/.gemini/antigravity/brain/8c5e5e64-ca26-406a-955a-1a2925588a8a")
HAS_MAGICK = bool(shutil.which("magick") or shutil.which("convert"))
HAS_TESSERACT = bool(shutil.which("tesseract"))


def _make_solid_png(width: int = 64, height: int = 48, rgb: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    """Create a valid minimal RGB PNG in pure Python (zero Pillow needed)."""
    sig = b"\x89PNG\r\n\x1a\n"

    def chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    idat = zlib.compress(raw, level=6)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _make_text_png(path: Path, lines: list[str], bg: str = "white", fg: str = "black", size: str = "900x420") -> Path:
    """Render crisp text onto a PNG using ImageMagick for synthetic OCR tests."""
    magick = shutil.which("magick") or shutil.which("convert")
    assert magick is not None
    text = "\n".join(lines)
    cmd = [
        magick,
        "-size", size,
        f"xc:{bg}",
        "-fill", fg,
        "-pointsize", "28",
        "-gravity", "NorthWest",
        "-annotate", "+30+30", text,
        str(path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=10)
    return path


def _data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


class TestVisualOrganCore(unittest.TestCase):
    def test_status_reports_honest_capabilities(self):
        st = visual_organ_status(force_refresh=True)
        self.assertTrue(st["ready"])
        self.assertEqual(st["ocr_available"], HAS_TESSERACT)
        self.assertIn("png", st["supported_formats"])
        self.assertIn("vision_encoder_backend", st)
        if (REPO_ROOT / ".cache" / "vision-encoder" / "config.json").is_file() and HAS_MAGICK:
            self.assertTrue(st["clip_cached"])
            self.assertEqual(st["vision_encoder_backend"], "siglip2")

    def test_pure_python_png_parsing_and_data_uri(self):
        png = _make_solid_png(120, 80, (240, 240, 240))
        img = load_image_input(_data_uri(png))
        self.assertEqual(img.fmt, "png")
        self.assertEqual(img.width, 120)
        self.assertEqual(img.height, 80)
        self.assertEqual(img.orientation, "landscape")
        self.assertEqual(img.source_kind, "data_uri")
        if img.pixel_stats is not None:
            self.assertEqual(img.pixel_stats.theme, "light")

    def test_rejects_remote_url_and_garbage_bytes(self):
        with self.assertRaises(ValueError):
            load_image_input("https://example.com/test.png")
        with self.assertRaises(ValueError):
            load_image_input(b"not an image at all")

    def test_blank_image_honest_abstention(self):
        png = _make_solid_png(160, 120, (30, 30, 35))
        res = analyze_image(_data_uri(png), question="What is the invoice total?", include_embedding=True)
        self.assertTrue(res["ok"])
        self.assertTrue(res["abstained"])
        self.assertFalse(res["answered"])
        self.assertEqual(res["classification"]["top_label"], "photo_or_non_text")
        st = visual_organ_status()
        expected_dim = 768 if st["clip_cached"] else 64
        self.assertEqual(res["embedding"]["dim"], expected_dim)

        meta = analyze_image(_data_uri(png), question="What dimensions is this image?")
        self.assertTrue(meta["answered"])
        self.assertFalse(meta["abstained"])
        self.assertIn("160x120", meta["answer"])

    def test_extract_user_images_openai_shapes(self):
        uri = _data_uri(_make_solid_png(16, 16))
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read this receipt"},
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            },
            {
                "role": "user",
                "content": "<system-reminder>Current time: 14:00</system-reminder>",
            },
        ]
        got = extract_user_images(msgs)
        self.assertEqual(got, [uri])

    @unittest.skipUnless(HAS_MAGICK and HAS_TESSERACT, "requires ImageMagick and tesseract")
    def test_synthetic_receipt_code_and_diagram(self):
        with tempfile.TemporaryDirectory(prefix="rebar_vis_test_") as td:
            td_path = Path(td)

            # 1. Synthetic receipt
            receipt_png = _make_text_png(
                td_path / "receipt.png",
                [
                    "ACME CAFE RECEIPT",
                    "Date: 2026-12-20",
                    "Item              Amount",
                    "Espresso          USD 4.50",
                    "Croissant         USD 5.50",
                    "Sandwich          USD 12.00",
                ],
            )
            r_rec = analyze_image(
                str(receipt_png),
                question="What is the total amount?",
                include_embedding=True,
            )
            self.assertTrue(r_rec["answered"])
            self.assertEqual(r_rec["classification"]["top_label"], "receipt_invoice")
            self.assertIn("22.00", r_rec["answer"])

            # Custom zero-shot label routing
            r_lbl = analyze_image(
                str(receipt_png),
                labels=["cafe receipt invoice", "python source code", "weather satellite map"],
            )
            self.assertEqual(r_lbl["classification"]["top_label"], "cafe receipt invoice")

            # 2. Synthetic Python code screenshot
            code_png = _make_text_png(
                td_path / "code.png",
                [
                    "import json",
                    "def compute_tax(amount: float) -> float:",
                    "    return round(amount * 0.08, 2)",
                    "class InvoiceError(Exception):",
                    "    pass",
                ],
            )
            r_code = analyze_image(
                str(code_png),
                question="What does compute_tax return?",
                include_embedding=True,
            )
            self.assertEqual(r_code["classification"]["top_label"], "code_snippet")
            self.assertTrue(r_code["answered"])
            self.assertIn("compute_tax", r_code["answer"])

            # 3. Synthetic diagram / flowchart
            diag_png = _make_text_png(
                td_path / "diagram.png",
                [
                    "Architecture Flowchart Pipeline",
                    "Stage 1: Input Query --> Router",
                    "Stage 2: Router --> Retriever",
                    "Stage 3: Retriever --> Verifier --> Output",
                ],
            )
            r_diag = analyze_image(
                str(diag_png),
                question="What is Stage 2 in this pipeline?",
                include_embedding=True,
            )
            self.assertEqual(r_diag["classification"]["top_label"], "diagram_chart")
            self.assertTrue(r_diag["answered"])
            self.assertIn("Router", r_diag["answer"])

            # Embedding similarity sanity: self-similarity == 1.0, different images < 1.0
            e_rec = r_rec["embedding"]["vector"]
            e_code = r_code["embedding"]["vector"]
            self.assertAlmostEqual(cosine_similarity(e_rec, e_rec), 1.0, places=4)
            self.assertLess(cosine_similarity(e_rec, e_code), 0.99)

    @unittest.skipUnless(
        HAS_TESSERACT and (SCREENSHOT_DIR / "rebar_ui_fact_and_expenses.png").is_file(),
        "requires tesseract and real UI screenshots",
    )
    def test_real_ui_screenshots_grounding_and_abstention(self):
        exp_path = str(SCREENSHOT_DIR / "rebar_ui_fact_and_expenses.png")
        r_lunch = analyze_image(exp_path, question="What is the total of all Lunch expenses?")
        self.assertTrue(r_lunch["answered"])
        self.assertFalse(r_lunch["abstained"])
        self.assertIn("55.00", r_lunch["answer"])
        self.assertGreaterEqual(len(r_lunch["citations"]), 2)

        r_abstain = analyze_image(exp_path, question="What is the user phone number?")
        self.assertTrue(r_abstain["abstained"])
        self.assertFalse(r_abstain["answered"])
        self.assertEqual(r_abstain["reason"], "ungrounded_visual_query")

        mermaid_path = str(SCREENSHOT_DIR / "rebar_ui_argparse_mermaid.png")
        r_arg = analyze_image(mermaid_path, question="What does this image show about argparse?")
        self.assertTrue(r_arg["answered"])
        self.assertIn(r_arg["classification"]["top_label"], ("diagram_chart", "screenshot_ui"))
        self.assertIn("argparse", r_arg["answer"].lower())

        mut_path = str(SCREENSHOT_DIR / "rebar_ui_mutable_default.png")
        r_mut = analyze_image(mut_path, question="What does this say about mutable default?")
        self.assertTrue(r_mut["answered"])
        self.assertIn(r_mut["reason"], ("ocr_idf_typed", "ocr_idf_unit"))
        self.assertIn("mutable", r_mut["answer"].lower())

    @unittest.skipUnless(
        visual_organ_status()["clip_cached"]
        and (SCREENSHOT_DIR / "rebar_ui_argparse_mermaid.png").is_file()
        and (SCREENSHOT_DIR / "rebar_ui_fact_and_expenses.png").is_file()
        and (SCREENSHOT_DIR / "rebar_ui_mutable_default.png").is_file(),
        "requires cached SigLIP2 vision encoder and real UI screenshots",
    )
    def test_real_zero_shot_siglip2_on_screenshots(self):
        labels = [
            "flowchart or mermaid diagram",
            "expenses table or financial ledger",
            "python code snippet",
        ]
        mermaid = analyze_image(
            str(SCREENSHOT_DIR / "rebar_ui_argparse_mermaid.png"),
            labels=labels,
            include_embedding=True,
        )
        expenses = analyze_image(
            str(SCREENSHOT_DIR / "rebar_ui_fact_and_expenses.png"),
            labels=labels,
            include_embedding=True,
        )
        code = analyze_image(
            str(SCREENSHOT_DIR / "rebar_ui_mutable_default.png"),
            labels=labels,
            include_embedding=True,
        )

        self.assertEqual(mermaid["classification"]["backend"], "siglip2")
        self.assertEqual(mermaid["classification"]["top_label"], "flowchart or mermaid diagram")
        self.assertEqual(expenses["classification"]["backend"], "siglip2")
        self.assertEqual(expenses["classification"]["top_label"], "expenses table or financial ledger")
        self.assertEqual(code["classification"]["backend"], "siglip2")
        self.assertEqual(code["classification"]["top_label"], "python code snippet")

        self.assertEqual(mermaid["embedding"]["dim"], 768)
        self.assertEqual(mermaid["embedding"]["backend"], "siglip2")
        sim_same = cosine_similarity(mermaid["embedding"]["vector"], mermaid["embedding"]["vector"])
        sim_diff = cosine_similarity(mermaid["embedding"]["vector"], expenses["embedding"]["vector"])
        self.assertAlmostEqual(sim_same, 1.0, places=4)
        self.assertLess(sim_diff, 0.95)

    @unittest.skipUnless(
        visual_organ_status()["clip_cached"]
        and (SCREENSHOT_DIR / ".user_uploaded" / "uploaded_media_1797961886563.jpg").is_file(),
        "requires cached SigLIP2 vision encoder and kittens-on-train photo",
    )
    def test_siglip2_multi_concept_bank_and_photo_guard(self):
        photo_path = str(SCREENSHOT_DIR / ".user_uploaded" / "uploaded_media_1797961886563.jpg")

        summary = describe_visual_concepts(photo_path, top_k=4)
        self.assertIn("cat", summary.lower())
        self.assertTrue("train" in summary.lower() or "locomotive" in summary.lower())

        vc = lookup_visual_concepts(photo_path, top_k=4)
        self.assertIsNotNone(vc)
        self.assertGreaterEqual(vc["bank_size"], 150)
        # Cache-warm lookup is sub-ms on the box; a cold interpreter plus JSON
        # bank load measured 6-7 ms, so keep a stable bound above that noise.
        self.assertLess(vc["lookup_ms"], 20.0)
        self.assertTrue((REPO_ROOT / ".cache" / "vision-encoder" / "concept_bank.npz").is_file())

        for q in ("What is in this image?", "Describe this image", "What do you see?"):
            turn = handle_visual_chat_turn([photo_path], q)
            self.assertEqual(turn["status"], "done")
            self.assertEqual(turn["reason"], "visual_concepts_grounded")
            res0 = turn["vision"]["results"][0]
            self.assertEqual(res0["classification"]["top_label"], "photo_or_non_text")
            self.assertIn("cat", res0["answer"].lower())
            self.assertTrue("train" in res0["answer"].lower() or "locomotive" in res0["answer"].lower())
            self.assertIn("no readable text", res0["answer"].lower())

        # Blank solid PNG still guards against hallucinating objects
        blank_vc = lookup_visual_concepts(_data_uri(_make_solid_png(160, 120, (30, 30, 35))), top_k=4)
        self.assertIsNotNone(blank_vc)
        self.assertEqual(blank_vc["subjects"], [])
        self.assertIn("blank solid", blank_vc["summary"].lower())

        # Spatial 3-crop grid (left / center / right) in one batched SigLIP2 pass
        spatial = describe_spatial_regions(photo_path)
        self.assertIsNotNone(spatial)
        self.assertTrue(spatial["matched"])
        self.assertLess(spatial["lookup_ms"], 200.0)
        self.assertIn("cat", (spatial["regions"]["left"]["top_label"] or "").lower())
        self.assertTrue(
            "train" in (spatial["regions"]["right"]["top_label"] or "").lower()
            or "locomotive" in (spatial["regions"]["right"]["top_label"] or "").lower()
        )

        sp_turn = handle_visual_chat_turn([photo_path], "What is on the left and right side of this image?")
        self.assertEqual(sp_turn["status"], "done")
        self.assertEqual(sp_turn["reason"], "visual_spatial_grounded")
        self.assertIn("left:", sp_turn["reply"].lower())
        self.assertIn("right:", sp_turn["reply"].lower())

    def test_contextual_ocr_correction_rules(self):
        # 1. Repairs latency artifacts ONLY when other lines contain ms
        lines_ms = [
            OcrLine(1, "Step 1: 2.1ms", 92.0, (0, 0, 100, 20), 3),
            OcrLine(2, "Step 2: 12.ans", 85.0, (0, 25, 100, 20), 3),
            OcrLine(3, "Step 3: 4,25s", 84.0, (0, 50, 100, 20), 3),
        ]
        fixed_ms = _contextual_ocr_correct(lines_ms)
        self.assertEqual(fixed_ms[0].text, "Step 1: 2.1ms")
        self.assertEqual(fixed_ms[1].text, "Step 2: 12.4ms")
        self.assertEqual(fixed_ms[2].text, "Step 3: 4.25ms")

        # Without other ms lines, do not alter clean/ambiguous text
        no_ms_ctx = [OcrLine(1, "ref 12.ans 4,25s", 90.0, (0, 0, 100, 20), 3)]
        self.assertEqual(_contextual_ocr_correct(no_ms_ctx)[0].text, "ref 12.ans 4,25s")

        # 2. Repairs leading 5->dollar ONLY with >=2 other $ lines and price/total context
        lines_price = [
            OcrLine(1, "Espresso $4.50", 92.0, (0, 0, 100, 20), 2),
            OcrLine(2, "Croissant $5.50", 92.0, (0, 25, 100, 20), 2),
            OcrLine(3, "Total: 510.00", 88.0, (0, 50, 100, 20), 2),
            OcrLine(4, "Order ID 512.34", 92.0, (0, 75, 100, 20), 3),
        ]
        fixed_price = _contextual_ocr_correct(lines_price)
        self.assertEqual(fixed_price[2].text, "Total: $10.00")
        self.assertEqual(fixed_price[3].text, "Order ID 512.34")

    @unittest.skipUnless(HAS_MAGICK and HAS_TESSERACT, "requires ImageMagick and tesseract")
    def test_transparent_png_and_tiny_image_ocr_preprocessing(self):
        magick = shutil.which("magick") or shutil.which("convert")
        assert magick is not None
        with tempfile.TemporaryDirectory(prefix="rebar_vis_alpha_") as td:
            td_p = Path(td)
            light_fg = td_p / "light_transparent.png"
            subprocess.run(
                [
                    magick, "-size", "280x90", "xc:none",
                    "-fill", "#eeeeee", "-pointsize", "28",
                    "-annotate", "+20+55", "ALPHA OCR 88",
                    str(light_fg),
                ],
                check=True,
                capture_output=True,
                timeout=10,
            )
            img = load_image_input(str(light_fg))
            ocr = extract_ocr(img)
            self.assertGreater(ocr.word_count, 0)
            self.assertIn("ALPHA", ocr.full_text.upper())

    def test_row_band_ocr_grouping_and_adjacent_line_context(self):
        # 1. Split-column table where key and value are separate OcrLines on the same Y-band
        table_lines = [
            OcrLine(1, "Model", 95.0, (20, 20, 80, 20), 1),
            OcrLine(2, "Latency", 95.0, (260, 22, 90, 20), 1),
            OcrLine(3, "siglip2-gpu", 94.0, (20, 60, 120, 20), 1),
            OcrLine(4, "14.2ms", 93.0, (260, 62, 80, 20), 1),
            OcrLine(5, "tesseract-cpu", 92.0, (20, 100, 140, 20), 1),
            OcrLine(6, "88.5ms", 91.0, (260, 101, 80, 20), 1),
        ]
        grouped = _group_ocr_rows(table_lines)
        self.assertEqual(len(grouped), 3)
        self.assertIn("siglip2-gpu", grouped[1].text)
        self.assertIn("14.2ms", grouped[1].text)

        img = load_image_input(_data_uri(_make_solid_png(400, 200, (250, 250, 250))))
        ocr_tbl = OcrResult(
            available=True,
            backend="tesseract",
            lang="eng",
            full_text="\n".join(ln.text for ln in table_lines),
            lines=table_lines,
            word_count=6,
            mean_confidence=93.3,
        )
        cls_tbl = ClassificationResult("table_spreadsheet", 0.92, [], "tesseract+structural")
        qa_tbl = answer_visual_question(img, ocr_tbl, cls_tbl, question="What is the latency for siglip2-gpu?")
        self.assertTrue(qa_tbl.answered)
        self.assertIn("14.2ms", qa_tbl.answer)
        self.assertIn("siglip2-gpu", qa_tbl.answer)

        # 2. Adjacent-line context: entity/header on line i, time/value on line i+1
        cal_lines = [
            OcrLine(1, "Upcoming Events", 95.0, (20, 20, 180, 22), 2),
            OcrLine(2, "Contract review with Pablo", 94.0, (20, 60, 260, 22), 4),
            OcrLine(3, "Thu 3:00 PM - Room 4B", 93.0, (20, 95, 220, 20), 5),
        ]
        ocr_cal = OcrResult(
            available=True,
            backend="tesseract",
            lang="eng",
            full_text="\n".join(ln.text for ln in cal_lines),
            lines=cal_lines,
            word_count=11,
            mean_confidence=94.0,
        )
        cls_cal = ClassificationResult("screenshot_ui", 0.88, [], "tesseract+structural")
        qa_cal = answer_visual_question(img, ocr_cal, cls_cal, question="When is Contract review with Pablo?")
        self.assertTrue(qa_cal.answered)
        self.assertIn("Contract review with Pablo", qa_cal.answer)
        self.assertIn("Thu 3:00 PM", qa_cal.answer)

    def test_expanded_concept_bank_size_and_chips(self):
        self.assertGreaterEqual(len(_CONCEPT_BANK), 600)
        self.assertLessEqual(len(_CONCEPT_BANK), 1000)

        # Receipt chips with extracted numeric total
        rec_chips = _build_visual_action_chips([
            {
                "classification": {"top_label": "receipt_invoice"},
                "ocr": {"word_count": 12, "lines": [{"text": "Total: $42.50"}]},
                "reason": "ocr_numeric_grounded",
                "answer": "Grounded total across 1 extracted line(s): 42.50.",
            }
        ])
        self.assertEqual(len(rec_chips), 2)
        self.assertEqual(rec_chips[0]["label"], "Add to Expenses")
        self.assertEqual(rec_chips[0]["send"], "add expense 42.50 from receipt")
        self.assertEqual(rec_chips[0]["kind"], "next")
        self.assertEqual(rec_chips[1]["label"], "Save to Archive")

        # Document / code / screenshot chips
        doc_chips = _build_visual_action_chips([
            {
                "classification": {"top_label": "code_snippet"},
                "ocr": {"word_count": 20, "lines": [{"text": "def foo(): return 1"}]},
                "reason": "visual_summary_grounded",
                "answer": "code_snippet",
            }
        ])
        self.assertEqual(len(doc_chips), 2)
        self.assertEqual(doc_chips[0]["label"], "Save to Archive")
        self.assertEqual(doc_chips[0]["send"], "save this document to my archive")
        self.assertEqual(doc_chips[1]["label"], "Summarize text")
        self.assertEqual(doc_chips[1]["kind"], "next")

    @unittest.skipUnless(HAS_MAGICK and HAS_TESSERACT, "requires ImageMagick and tesseract")
    def test_handle_visual_chat_turn_emits_ui_chips(self):
        with tempfile.TemporaryDirectory(prefix="rebar_vis_chips_") as td:
            receipt_png = _make_text_png(
                Path(td) / "receipt_chips.png",
                [
                    "CAFE RECEIPT",
                    "Latte   USD 4.50",
                    "Muffin  USD 3.50",
                ],
            )
            turn = handle_visual_chat_turn([str(receipt_png)], "What is the total?")
            self.assertIn("ui", turn)
            labels = [c["label"] for c in turn["ui"]]
            self.assertIn("Add to Expenses", labels)
            self.assertIn("Save to Archive", labels)
            exp_chip = next(c for c in turn["ui"] if c["label"] == "Add to Expenses")
            self.assertIn("8.00", exp_chip["send"])
            self.assertEqual(exp_chip["kind"], "next")


class TestVisualOrganHttpWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["REBAR_ALLOW_ANONYMOUS"] = "1"
        os.environ["REBAR_DECODER"] = "0"
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="rebar_vis_http_")
        os.environ["REBAR_TOOL_DATA"] = cls._tmpdir.name

        import rebar_api
        cls.api = rebar_api
        cls.api.ALLOW_ANONYMOUS = True
        cls.server = rebar_api.ThreadingHTTPServer(("127.0.0.1", 0), rebar_api.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmpdir.cleanup()

    def _req(self, method: str, path: str, body=None) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        return resp.status, json.loads(raw)

    def test_health_and_capabilities_expose_visual_organ(self):
        code, health = self._req("GET", "/health")
        self.assertEqual(code, 200)
        self.assertTrue(health["ok"])
        self.assertIn("visual_organ", health)
        self.assertTrue(health["visual_organ"]["ready"])

        code, caps = self._req("GET", "/v1/rebar/capabilities")
        self.assertEqual(code, 200)
        self.assertIn("visual_organ", caps)
        self.assertTrue(caps["visual_organ"]["ready"])

    def test_vision_endpoint_valid_and_invalid(self):
        uri = _data_uri(_make_solid_png(100, 60, (245, 245, 245)))
        code, data = self._req(
            "POST",
            "/v1/rebar/vision",
            {"image_url": uri, "question": "What dimensions is this image?", "include_embedding": True},
        )
        self.assertEqual(code, 200)
        self.assertTrue(data["ok"])
        self.assertTrue(data["answered"])
        self.assertIn("100x60", data["answer"])
        expected_dim = 768 if visual_organ_status()["clip_cached"] else 64
        self.assertEqual(data["embedding"]["dim"], expected_dim)

        code_bad, _ = self._req("POST", "/v1/rebar/vision", {"question": "missing image"})
        self.assertEqual(code_bad, 400)

        code_remote, _ = self._req("POST", "/v1/rebar/vision", {"image_url": "https://example.com/a.png"})
        self.assertEqual(code_remote, 400)

    @unittest.skipUnless(HAS_MAGICK and HAS_TESSERACT, "requires ImageMagick and tesseract")
    def test_chat_completions_multimodal_image_url(self):
        with tempfile.TemporaryDirectory(prefix="rebar_vis_chat_") as td:
            png_path = _make_text_png(
                Path(td) / "invoice.png",
                [
                    "INVOICE #42",
                    "Item: Cloud GPU",
                    "Total: USD 149.00",
                ],
            )
            uri = _data_uri(png_path.read_bytes())

        code, resp = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "rebar",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is the total on this invoice?"},
                            {"type": "image_url", "image_url": {"url": uri}},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(code, 200)
        msg = resp["choices"][0]["message"]["content"]
        self.assertIn("149.00", msg)
        self.assertIn("Total: USD 149.00", msg)         # with the line it rests on

        # Ungrounded question over the same image must abstain honestly
        code2, resp2 = self._req(
            "POST",
            "/v1/chat/completions",
            {
                "model": "rebar",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What is the customer's passport number?"},
                            {"type": "image_url", "image_url": {"url": uri}},
                        ],
                    }
                ],
            },
        )
        self.assertEqual(code2, 200)
        msg2 = resp2["choices"][0]["message"]["content"]
        self.assertIn("cannot verify", msg2.lower())


if __name__ == "__main__":
    unittest.main()
