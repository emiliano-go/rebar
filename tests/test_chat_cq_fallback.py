"""Unit and HTTP integration tests for Tier-1 CQ semantic fallback in chat turns."""
from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOL_SYSTEM = REPO_ROOT / "tool_system"
for p in (str(REPO_ROOT), str(TOOL_SYSTEM)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("REBAR_ALLOW_ANONYMOUS", "1")

from core_py import sqlite_store  # noqa: E402
from organ.cq_chat_fallback import (  # noqa: E402
    gather_candidate_spans,
    try_cq_semantic_fallback,
)
from organ.cq_core_backend import load_default_cq_backend  # noqa: E402
import api_core  # noqa: E402
import api_cq  # noqa: E402
import rebar_api  # noqa: E402

INVOICE_TEXT = "Orthodontic Clinic Invoice #402 — Balance Paid: $185.00"


class _BrokenRustOrgan:
    def search_hits(self, query: str, k: int = 10, doc_ids=None):
        raise RuntimeError("simulated organ-rs archive corruption")


class TestChatCqFallbackUnit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_env = os.environ.pop("REBAR_CQ_MODEL", None)
        cls.backend = load_default_cq_backend()

    @classmethod
    def tearDownClass(cls):
        api_cq.reset_cq_backend()
        if cls.backend is not None:
            cls.backend.close()
        if cls._old_env is not None:
            os.environ["REBAR_CQ_MODEL"] = cls._old_env

    def test_semantic_hit_dentist_invoice_with_real_cq3_backend(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")

        with tempfile.TemporaryDirectory(prefix="rebar_cq_fb_") as tmpdir:
            sqlite_store.save_records(
                tmpdir,
                "invoices",
                [{"id": "inv_402", "text": INVOICE_TEXT}],
            )
            sqlite_store.save_records(
                tmpdir,
                "shopping",
                [{"id": "s1", "item": "milk"}, {"id": "s2", "item": "eggs"}],
            )
            ctl = SimpleNamespace(data=tmpdir, docs=None)
            abstain = {
                "status": "abstain",
                "reason": "no_record",
                "ask": "how much did I pay the dentist?",
            }

            res = try_cq_semantic_fallback(
                ctl,
                "how much did I pay the dentist?",
                abstain,
                backend=self.backend,
            )
            self.assertEqual(res["status"], "done")
            self.assertEqual(res["tool"], "cq_semantic")
            self.assertEqual(res["action"], "answer")
            self.assertIn("$185.00", res["answer"])
            self.assertIn("$185.00", res["value"])
            self.assertIn(INVOICE_TEXT, res["value"])
            self.assertTrue(res["verdict"]["accepted"])
            self.assertEqual(res["verdict"]["label"], "entails")
            self.assertGreaterEqual(len(res["citations"]), 1)
            self.assertEqual(res["citations"][0]["snippet"], INVOICE_TEXT)
            self.assertIn("rerank", res["stage_ms"])
            self.assertIn("extract", res["stage_ms"])
            self.assertIn("verify", res["stage_ms"])

            rendered = api_core.render(res)
            self.assertIn("$185.00", rendered)
            self.assertIn(INVOICE_TEXT, rendered)

    def test_unanswerable_dentist_saturday_hours_abstains(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")

        with tempfile.TemporaryDirectory(prefix="rebar_cq_fb_") as tmpdir:
            sqlite_store.save_records(
                tmpdir,
                "invoices",
                [{"id": "inv_402", "text": INVOICE_TEXT}],
            )
            ctl = SimpleNamespace(data=tmpdir, docs=None)
            abstain = {
                "status": "abstain",
                "reason": "no_record",
                "ask": "what are the dentist Saturday hours?",
            }

            res = try_cq_semantic_fallback(
                ctl,
                "what are the dentist Saturday hours?",
                abstain,
                backend=self.backend,
            )
            self.assertEqual(res, abstain)
            self.assertEqual(res["status"], "abstain")

    def test_ineligible_abstain_reasons_never_overridden(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")

        with tempfile.TemporaryDirectory(prefix="rebar_cq_fb_") as tmpdir:
            sqlite_store.save_records(
                tmpdir,
                "invoices",
                [{"id": "inv_402", "text": INVOICE_TEXT}],
            )
            ctl = SimpleNamespace(data=tmpdir, docs=None)
            for reason in ("unsupported", "access_denied"):
                abstain = {"status": "abstain", "reason": reason}
                res = try_cq_semantic_fallback(
                    ctl,
                    "how much did I pay the dentist?",
                    abstain,
                    backend=self.backend,
                )
                self.assertEqual(res, abstain)

    def test_a_broken_document_organ_is_an_error(self):
        with tempfile.TemporaryDirectory(prefix="rebar_cq_fb_") as tmpdir:
            records = [{"id": f"n{i}", "text": f"Note number {i} about project alpha"} for i in range(25)]
            sqlite_store.save_records(tmpdir, "notes", records)
            ctl = SimpleNamespace(data=tmpdir, docs={"rust": _BrokenRustOrgan()})

            with self.assertRaises(RuntimeError):
                gather_candidate_spans(ctl, "project alpha", max_candidates=8)
            ctl.docs = None
            self.assertEqual(len(gather_candidate_spans(ctl, "project alpha", max_candidates=8)), 8)

    def test_disabled_backend_returns_abstain_untouched(self):
        api_cq.set_cq_backend(None)
        try:
            ctl = SimpleNamespace(store={"invoices": [{"id": "inv_402", "text": INVOICE_TEXT}]})
            abstain = {"status": "abstain", "reason": "no_tool"}
            res = try_cq_semantic_fallback(ctl, "how much did I pay the dentist?", abstain)
            self.assertEqual(res, abstain)
        finally:
            api_cq.reset_cq_backend()


class TestChatCqFallbackHttpIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._old_env = os.environ.pop("REBAR_CQ_MODEL", None)
        cls.backend = load_default_cq_backend()
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="rebar_cq_http_")
        cls._data_dir = cls._tmpdir.name

        cls._test_ctl = rebar_api.tool_ctl.ToolCtl(
            user="test_cq_http_user",
            data=cls._data_dir,
        )
        cls._user_data_dir = cls._test_ctl.data

        # Seed SQLite records in the user's actual workspace data directory.
        sqlite_store.save_records(
            cls._user_data_dir,
            "invoices",
            [{"id": "inv_402", "text": INVOICE_TEXT}],
        )
        sqlite_store.save_records(
            cls._user_data_dir,
            "shopping",
            [{"id": "shop_1", "item": "coffee beans"}],
        )
        sqlite_store.save_records(
            cls._user_data_dir,
            "contacts",
            [{"id": "c_1", "title": "Alice Smith", "phone": "555-0101"}],
        )

        cls._orig_allow_anon = rebar_api.ALLOW_ANONYMOUS
        cls._orig_api_key = rebar_api.API_KEY
        cls._orig_api_keys = rebar_api.API_KEYS
        cls._orig_turn_ctl = rebar_api.Handler._turn_ctl

        rebar_api.ALLOW_ANONYMOUS = True
        rebar_api.API_KEY = ""
        rebar_api.API_KEYS = {}
        rebar_api.Handler._turn_ctl = lambda self: cls._test_ctl
        api_cq.set_cq_backend(cls.backend)

        cls.server = rebar_api.ThreadingHTTPServer(("127.0.0.1", 0), rebar_api.Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        rebar_api.ALLOW_ANONYMOUS = cls._orig_allow_anon
        rebar_api.API_KEY = cls._orig_api_key
        rebar_api.API_KEYS = cls._orig_api_keys
        rebar_api.Handler._turn_ctl = cls._orig_turn_ctl
        api_cq.reset_cq_backend()
        if cls.backend is not None:
            cls.backend.close()
        cls._tmpdir.cleanup()
        if cls._old_env is not None:
            os.environ["REBAR_CQ_MODEL"] = cls._old_env

    def _chat(self, prompt: str) -> Tuple[int, Dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        body = json.dumps({
            "model": "rebar",
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status, data
        finally:
            conn.close()

    def test_http_chat_semantic_hit_dentist(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")

        code, data = self._chat("how much did I pay the dentist?")
        self.assertEqual(code, 200)
        msg = data["choices"][0]["message"]
        content = msg["content"]
        self.assertIn("$185.00", content)
        self.assertIn(INVOICE_TEXT, content)
        self.assertTrue(len(msg.get("evidence") or []) >= 1)

    def test_http_chat_unanswerable_saturday_hours_abstains(self):
        if self.backend is None:
            self.skipTest("no .rbcq model or librebar_decoder.so available")

        code, data = self._chat("what are the dentist Saturday hours?")
        self.assertEqual(code, 200)
        content = data["choices"][0]["message"]["content"]
        self.assertNotIn("$185.00", content)
        self.assertNotIn("Orthodontic Clinic Invoice #402", content)

    def test_http_chat_tier0_queries_unaffected(self):
        code1, data1 = self._chat("what is on my shopping list")
        self.assertEqual(code1, 200)
        self.assertIn("coffee beans", data1["choices"][0]["message"]["content"].lower())

        code2, data2 = self._chat("list my contacts")
        self.assertEqual(code2, 200)
        self.assertIn("alice smith", data2["choices"][0]["message"]["content"].lower())

        code3, data3 = self._chat("What time is it?")
        self.assertEqual(code3, 200)
        content3 = data3["choices"][0]["message"]["content"]
        self.assertIn(":", content3)
        self.assertNotIn(INVOICE_TEXT, content3)

    def test_mt2_t4_unresolved_pronoun_never_hijacks_doc_archive(self):
        class _BashManualOrgan:
            def __init__(self):
                self.called = False

            def search_hits(self, query: str, k: int = 10, doc_ids=None):
                self.called = True
                return [
                    {
                        "doc_id": "Bash Reference Manual.html",
                        "text": "The wait builtin waits for each specified process to finish.",
                        "score": 0.9,
                    }
                ]

        fake_organ = _BashManualOrgan()
        with tempfile.TemporaryDirectory(prefix="rebar_pronoun_") as tmpdir:
            ctl = SimpleNamespace(data=tmpdir, docs={"rust": fake_organ})
            abstain = {"status": "abstain", "reason": "no_tool", "ask": "did she finish that?"}
            res = try_cq_semantic_fallback(ctl, "did she finish that?", abstain, backend=self.backend)
            self.assertEqual(res["status"], "abstain")
            self.assertEqual(res["reason"], "unresolved_referent")
            self.assertFalse(fake_organ.called, "doc archive must never be searched for unresolved pronouns")
            self.assertIn("who", (res.get("question") or "").lower())

    def test_conditional_write_mutation_guard_blocks_hypothetical_expense(self):
        with tempfile.TemporaryDirectory(prefix="rebar_cond_guard_") as tmpdir:
            ctl = rebar_api.tool_ctl.ToolCtl(user="cond_guard_user", data=tmpdir)
            res = ctl.turn("if I spent over 50 dollars on coffee, tell me my motto")
            self.assertEqual(res.get("status"), "abstain")
            self.assertNotEqual(res.get("status"), "done")
            loaded = sqlite_store.load_records(ctl.data, "expenses")
            records = loaded[1] if loaded is not None else []
            self.assertEqual(records, [], f"conditional query must never create an expense: {records}")


if __name__ == "__main__":
    unittest.main()
